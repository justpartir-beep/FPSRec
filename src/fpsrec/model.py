from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ViewOutputs:
    user_social: torch.Tensor
    user_item: torch.Tensor
    user_aug: torch.Tensor
    item_user: torch.Tensor
    item_aug: torch.Tensor


class InterDenoiseGate(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.user_item_proj = nn.Linear(embedding_dim, embedding_dim)
        self.user_social_proj = nn.Linear(embedding_dim, embedding_dim)
        self.mix_proj = nn.Linear(embedding_dim, embedding_dim)
        self.enhance_proj = nn.Linear(embedding_dim * 2, embedding_dim)

    def forward(self, user_item: torch.Tensor, user_social: torch.Tensor) -> torch.Tensor:
        forget_logits = (
            self.user_item_proj(user_item)
            + self.user_social_proj(user_social)
            + self.mix_proj(user_item * user_social)
        )
        forget = torch.sigmoid(forget_logits)
        enhance = torch.sigmoid(self.enhance_proj(torch.cat([user_item, user_social], dim=-1)))
        return forget * user_social + enhance * torch.tanh(self.user_social_proj(user_social))


class FPSRecModel(nn.Module):
    def __init__(self, num_users: int, num_items: int, config: dict[str, Any]):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_nodes = num_users + num_items
        self.embedding_dim = int(config["embedding_dim"])
        self.n_layers_ui = int(config["n_layers_ui"])
        self.n_layers_social = int(config["n_layers_social"])
        self.kd_temperature = float(config["kd_temperature"])
        self.gcl_temperature = float(config["gcl_temp"])
        self.l2_reg = float(config["l2_reg"])
        self.edge_dropout = float(config["dropout"])

        self.interaction_embedding = nn.Embedding(self.num_nodes, self.embedding_dim)
        self.social_embedding = nn.Embedding(self.num_users, self.embedding_dim)
        self.rating_embedding = nn.Embedding(6, self.embedding_dim)
        self.attention_logits = nn.Parameter(torch.tensor([1.0, 1.0], dtype=torch.float32))
        self.student_item_proj = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
        self.inter_denoise_gate = InterDenoiseGate(self.embedding_dim)

        nn.init.xavier_uniform_(self.interaction_embedding.weight)
        nn.init.xavier_uniform_(self.social_embedding.weight)
        nn.init.xavier_uniform_(self.rating_embedding.weight)
        nn.init.xavier_uniform_(self.student_item_proj.weight)

    def _zero(self) -> torch.Tensor:
        return torch.tensor(0.0, device=self.interaction_embedding.weight.device)

    def _weighted_mean(
        self,
        dst_index: torch.Tensor,
        messages: torch.Tensor,
        weights: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        weighted_messages = messages * weights.unsqueeze(-1)
        output = messages.new_zeros((num_nodes, messages.size(-1)))
        output.index_add_(0, dst_index, weighted_messages)
        denom = weights.new_zeros((num_nodes,))
        denom.index_add_(0, dst_index, weights)
        return output / denom.clamp_min(1e-8).unsqueeze(-1)

    def _segment_softmax(self, values: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
        if values.numel() == 0:
            return values
        max_values = values.new_full((num_segments,), float("-inf"))
        max_values.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
        shifted = values - max_values[index]
        exp_values = torch.exp(shifted)
        sums = values.new_zeros((num_segments,))
        sums.index_add_(0, index, exp_values)
        return exp_values / sums[index].clamp_min(1e-12)

    def _lightgcn_step(
        self,
        node_repr: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        if src.numel() == 0:
            return node_repr.new_zeros(node_repr.shape)
        if edge_weight is None:
            edge_weight = torch.ones(src.size(0), dtype=node_repr.dtype, device=node_repr.device)
        degree = edge_weight.new_zeros((self.num_nodes,))
        degree.index_add_(0, src, edge_weight)
        norm = edge_weight * degree[src].clamp_min(1e-12).pow(-0.5) * degree[dst].clamp_min(1e-12).pow(-0.5)
        output = node_repr.new_zeros(node_repr.shape)
        output.index_add_(0, dst, node_repr[src] * norm.unsqueeze(-1))
        return output

    def _interaction_edge_weights(
        self,
        struct_weights: torch.Tensor,
        llm_weights: torch.Tensor,
    ) -> torch.Tensor:
        feature_scores = torch.stack([struct_weights.float(), llm_weights.float()], dim=-1)
        if feature_scores.numel() == 0 or torch.allclose(feature_scores, torch.zeros_like(feature_scores)):
            return torch.ones(struct_weights.shape[0], dtype=torch.float32, device=struct_weights.device)
        coefficients = F.softplus(self.attention_logits)
        extra = torch.matmul(feature_scores, coefficients)
        extra = extra / extra.mean().clamp_min(1e-6)
        return 1.0 + 0.1 * extra

    def _drop_edges(self, *tensors: torch.Tensor, drop_probability: float) -> tuple[torch.Tensor, ...]:
        if not tensors or tensors[0].numel() == 0 or drop_probability <= 0.0:
            return tensors
        keep_mask = torch.rand(tensors[0].shape[0], device=tensors[0].device) > drop_probability
        if not torch.any(keep_mask):
            keep_mask[torch.randint(0, keep_mask.numel(), (1,), device=keep_mask.device)] = True
        return tuple(tensor[keep_mask] for tensor in tensors)

    def _encode_interaction_view(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        rating_ids: torch.Tensor,
        ratings: torch.Tensor,
        struct_weights: torch.Tensor,
        llm_weights: torch.Tensor,
        perturbed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rating_ids, ratings

        user_nodes = users
        item_nodes = items + self.num_users
        base_edge_weights = self._interaction_edge_weights(struct_weights, llm_weights)
        src = torch.cat([user_nodes, item_nodes], dim=0)
        dst = torch.cat([item_nodes, user_nodes], dim=0)
        edge_weights = torch.cat([base_edge_weights, base_edge_weights], dim=0)
        if perturbed:
            src, dst, edge_weights = self._drop_edges(src, dst, edge_weights, drop_probability=self.edge_dropout)

        node_repr = self.interaction_embedding.weight
        layers = [node_repr]
        for _ in range(self.n_layers_ui):
            node_repr = self._lightgcn_step(node_repr, src, dst, edge_weights)
            layers.append(node_repr)
        stacked = torch.stack(layers, dim=0).mean(dim=0)
        return stacked[: self.num_users], stacked[self.num_users :]

    def _encode_social_view(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        keep_probs: torch.Tensor,
        perturbed: bool = False,
    ) -> torch.Tensor:
        user_repr = self.social_embedding.weight
        layers = [user_repr]

        current_src = src
        current_dst = dst
        current_probs = keep_probs
        if perturbed:
            current_src, current_dst, current_probs = self._drop_edges(
                src,
                dst,
                keep_probs,
                drop_probability=0.0,
            )
            keep_mask = torch.rand(current_probs.shape[0], device=current_probs.device) <= current_probs
            if not torch.any(keep_mask):
                keep_mask[torch.randint(0, keep_mask.numel(), (1,), device=keep_mask.device)] = True
            current_src = current_src[keep_mask]
            current_dst = current_dst[keep_mask]
            current_probs = current_probs[keep_mask]

        if current_src.numel() == 0:
            return torch.stack(layers, dim=0).mean(dim=0)

        for _ in range(self.n_layers_social):
            if perturbed:
                edge_weights = self._segment_softmax(current_probs, current_dst, self.num_users)
            else:
                edge_weights = torch.ones_like(current_src, dtype=torch.float32, device=current_src.device)
            user_repr = self._weighted_mean(current_dst, user_repr[current_src], edge_weights, self.num_users)
            layers.append(user_repr)
        return torch.stack(layers, dim=0).mean(dim=0)

    def _contrastive_loss(self, social_repr: torch.Tensor, interaction_repr: torch.Tensor) -> torch.Tensor:
        if social_repr.numel() == 0 or interaction_repr.numel() == 0:
            return self._zero()
        positive = torch.sum(social_repr * interaction_repr, dim=-1)
        logits = torch.matmul(social_repr, interaction_repr.transpose(0, 1)) - positive[:, None]
        return torch.logsumexp(logits / self.gcl_temperature, dim=1).mean()

    def compute_inter_gcl_loss(
        self,
        inputs: dict[str, torch.Tensor],
        user_ids: torch.Tensor,
        config: dict[str, Any],
    ) -> torch.Tensor:
        if user_ids.numel() == 0:
            return self._zero()
        social_repr = self._encode_social_view(
            inputs["social_prop_src"],
            inputs["social_prop_dst"],
            inputs["social_prop_keep_probs"],
            perturbed=True,
        )
        interaction_repr, _ = self._encode_interaction_view(
            inputs["prop_users"],
            inputs["prop_items"],
            inputs["prop_rating_ids"],
            inputs["prop_ratings"],
            inputs["prop_struct_weights"],
            inputs["prop_llm_weights"],
            perturbed=True,
        )
        social_repr = F.normalize(social_repr, dim=1)
        interaction_repr = F.normalize(interaction_repr, dim=1)
        user_ids = torch.unique(user_ids)
        social_users = social_repr[user_ids]
        interaction_users = interaction_repr[user_ids]
        gated_social = self.inter_denoise_gate(interaction_users, social_users)
        gated_social = F.normalize(gated_social, dim=1)
        return float(config["lambda_inter_gcl"]) * self._contrastive_loss(gated_social, interaction_users)

    def compute_views(self, inputs: dict[str, torch.Tensor]) -> ViewOutputs:
        user_social = self._encode_social_view(
            inputs["social_prop_src"],
            inputs["social_prop_dst"],
            inputs["social_prop_keep_probs"],
            perturbed=False,
        )
        user_item, item_user = self._encode_interaction_view(
            inputs["prop_users"],
            inputs["prop_items"],
            inputs["prop_rating_ids"],
            inputs["prop_ratings"],
            inputs["prop_struct_weights"],
            inputs["prop_llm_weights"],
            perturbed=False,
        )
        user_aug, item_aug = self._encode_interaction_view(
            inputs["aug_prop_users"],
            inputs["aug_prop_items"],
            inputs["aug_prop_rating_ids"],
            inputs["aug_prop_ratings"],
            inputs["aug_prop_struct_weights"],
            inputs["aug_prop_llm_weights"],
            perturbed=False,
        )
        return ViewOutputs(
            user_social=user_social,
            user_item=user_item,
            user_aug=user_aug,
            item_user=item_user,
            item_aug=item_aug,
        )

    def compose_ranking_representations(
        self,
        views: ViewOutputs,
        config: dict[str, Any],
        training: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aug_key = "train_aug_view_weight" if training else "aug_view_weight"
        social_key = "train_rank_social_weight" if training else "rank_social_weight"
        aug_weight = float(config.get(aug_key, config.get("aug_view_weight", 0.1)))
        social_weight = float(config.get(social_key, config.get("rank_social_weight", 0.0)))
        user_repr = (1.0 - aug_weight) * views.user_item + aug_weight * views.user_aug
        item_repr = (1.0 - aug_weight) * views.item_user + aug_weight * views.item_aug
        if social_weight > 0.0:
            user_repr = (1.0 - social_weight) * user_repr + social_weight * views.user_social
        return user_repr, item_repr

    def _chunked_bpr(
        self,
        user_repr: torch.Tensor,
        item_repr: torch.Tensor,
        user_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        losses = []
        for start in range(0, user_ids.size(0), chunk_size):
            end = start + chunk_size
            batch_users = user_ids[start:end]
            batch_pos = pos_ids[start:end]
            batch_neg = neg_ids[start:end]
            pos_scores = (user_repr[batch_users] * item_repr[batch_pos]).sum(dim=-1)
            neg_scores = (user_repr[batch_users] * item_repr[batch_neg]).sum(dim=-1)
            losses.append(-F.logsigmoid(pos_scores - neg_scores).mean())
        return torch.stack(losses).mean() if losses else self._zero()

    def _chunked_social_bpr(
        self,
        user_repr: torch.Tensor,
        trustors: torch.Tensor,
        trustees: torch.Tensor,
        negatives: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        losses = []
        for start in range(0, trustors.size(0), chunk_size):
            end = start + chunk_size
            batch_trustors = trustors[start:end]
            batch_trustees = trustees[start:end]
            batch_neg = negatives[start:end]
            pos_scores = (user_repr[batch_trustors] * user_repr[batch_trustees]).sum(dim=-1)
            neg_scores = (user_repr[batch_trustors] * user_repr[batch_neg]).sum(dim=-1)
            losses.append(-F.logsigmoid(pos_scores - neg_scores).mean())
        return torch.stack(losses).mean() if losses else self._zero()

    def _similarity_alignment(
        self,
        left_repr: torch.Tensor,
        right_repr: torch.Tensor,
        left_ids: torch.Tensor,
        right_ids: torch.Tensor,
    ) -> torch.Tensor:
        if left_ids.numel() == 0 or right_ids.numel() == 0:
            return self._zero()
        left_scores = F.cosine_similarity(left_repr[left_ids], left_repr[right_ids], dim=-1)
        right_scores = F.cosine_similarity(right_repr[left_ids], right_repr[right_ids], dim=-1)
        return F.mse_loss(left_scores, right_scores)

    def _kd_loss(
        self,
        views: ViewOutputs,
        user_ids: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
    ) -> torch.Tensor:
        if user_ids.numel() == 0:
            return self._zero()
        teacher_pos = (views.user_aug[user_ids] * views.item_aug[pos_items]).sum(dim=-1)
        teacher_neg = (views.user_aug[user_ids] * views.item_aug[neg_items]).sum(dim=-1)
        teacher_logits = torch.stack([teacher_pos, teacher_neg], dim=-1) / self.kd_temperature

        projected_items = self.student_item_proj(views.item_user)
        student_pos = (views.user_social[user_ids] * projected_items[pos_items]).sum(dim=-1)
        student_neg = (views.user_social[user_ids] * projected_items[neg_items]).sum(dim=-1)
        student_logits = torch.stack([student_pos, student_neg], dim=-1) / self.kd_temperature

        teacher_probs = F.softmax(teacher_logits, dim=-1)
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (self.kd_temperature**2)

    def _sim_loss(
        self,
        user_social: torch.Tensor,
        sim_u: torch.Tensor,
        sim_v: torch.Tensor,
        sim_w: torch.Tensor,
        sim_neg_v: torch.Tensor,
    ) -> torch.Tensor:
        if sim_u.numel() == 0:
            return self._zero()
        pos_scores = (user_social[sim_u] * user_social[sim_v]).sum(dim=-1)
        neg_scores = (user_social[sim_u] * user_social[sim_neg_v]).sum(dim=-1)
        losses = -F.logsigmoid(pos_scores - neg_scores) * sim_w
        return losses.mean()

    def _l2_regularization(self) -> torch.Tensor:
        penalty = (
            self.interaction_embedding.weight.pow(2).mean()
            + self.social_embedding.weight.pow(2).mean()
            + self.rating_embedding.weight.pow(2).mean()
        )
        return self.l2_reg * penalty

    def compute_losses(
        self,
        inputs: dict[str, torch.Tensor],
        config: dict[str, Any],
        ui_negatives: torch.Tensor,
        social_negatives: torch.Tensor,
        sim_negatives: torch.Tensor,
        kd_user_ids: torch.Tensor,
        kd_pos_items: torch.Tensor,
        kd_neg_items: torch.Tensor,
        inter_gcl_user_ids: torch.Tensor,
        use_sgia: bool,
        use_cva: bool,
        use_inter_gcl: bool,
    ) -> tuple[torch.Tensor, dict[str, float], ViewOutputs]:
        views = self.compute_views(inputs)
        ui_user_repr, ui_item_repr = self.compose_ranking_representations(views, config, training=True)
        bpr_ui = self._chunked_bpr(
            ui_user_repr,
            ui_item_repr,
            inputs["users"],
            inputs["items"],
            ui_negatives,
            int(config["batch_size"]),
        )
        bpr_social = self._chunked_social_bpr(
            views.user_social,
            inputs["social_src"],
            inputs["social_dst"],
            social_negatives,
            int(config["batch_size"]),
        )
        sim_loss = self._sim_loss(views.user_social, inputs["sim_u"], inputs["sim_v"], inputs["sim_w"], sim_negatives) if use_sgia else self._zero()
        inter_gcl_loss = self.compute_inter_gcl_loss(inputs, inter_gcl_user_ids, config) if use_inter_gcl else self._zero()

        if use_cva:
            social_similarity = self._similarity_alignment(
                views.user_social,
                views.user_item,
                inputs["align_social_u"],
                inputs["align_social_v"],
            )
            interaction_similarity = self._similarity_alignment(
                views.user_item,
                views.user_aug,
                inputs["align_inter_u"],
                inputs["align_inter_v"],
            )
            kd_loss = self._kd_loss(views, kd_user_ids, kd_pos_items, kd_neg_items)
            cva_loss = (
                float(config["lambda_social_similarity"]) * social_similarity
                + float(config["lambda_interaction_similarity"]) * interaction_similarity
                + float(config["lambda_kd"]) * kd_loss
            )
        else:
            social_similarity = self._zero()
            interaction_similarity = self._zero()
            kd_loss = self._zero()
            cva_loss = self._zero()

        reg_loss = self._l2_regularization()
        total_loss = (
            float(config.get("lambda_ui_bpr", 1.0)) * bpr_ui
            + float(config["lambda_social_bpr"]) * bpr_social
            + inter_gcl_loss
            + float(config["lambda_sim"]) * sim_loss
            + float(config["lambda_cva"]) * cva_loss
            + reg_loss
        )
        loss_dict = {
            "loss": float(total_loss.detach().cpu()),
            "bpr_ui": float(bpr_ui.detach().cpu()),
            "bpr_social": float(bpr_social.detach().cpu()),
            "inter_gcl": float(inter_gcl_loss.detach().cpu()),
            "sim": float(sim_loss.detach().cpu()),
            "cva": float(cva_loss.detach().cpu()),
            "social_similarity": float(social_similarity.detach().cpu()),
            "interaction_similarity": float(interaction_similarity.detach().cpu()),
            "kd": float(kd_loss.detach().cpu()),
            "reg": float(reg_loss.detach().cpu()),
        }
        return total_loss, loss_dict, views
