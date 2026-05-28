import multiprocessing
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import time

cores = multiprocessing.cpu_count() // 4
Ks = [20, 50, 100]
max_K = max(Ks)
score_matrix = None
rated_dict = None
candidate_dict = None
score_adjustment_dict = None
user_blend_dict = None
user_num = None
item_num = None

def precision_at_k(r, k):
    assert k >= 1
    r = np.asarray(r)[:k]
    return np.mean(r)

def dcg_at_k(r, k):
    r = np.asfarray(r)[:k]
    return np.sum(r / np.log2(np.arange(2, r.size + 2)))


def ndcg_at_k(r, k, ground_truth):
    GT = set(ground_truth)
    if len(GT) > k :
        sent_list = [1.0] * k
    else:
        sent_list = [1.0]*len(GT) + [0.0]*(k-len(GT))
    dcg_max = dcg_at_k(sent_list, k)
    if not dcg_max:
        return 0.
    return dcg_at_k(r, k) / dcg_max


def recall_at_k(r, k, all_pos_num):
    r = r[:k]
    return np.sum(r) / all_pos_num


def hit_at_k(r, k):
    r = r[:k]
    if np.sum(r) > 0:
        return 1.
    else:
        return 0.
    
    
def test_one_user(uid):
    global score_matrix
    global rated_dict
    global candidate_dict
    global score_adjustment_dict
    global user_blend_dict
    global user_num
    global item_num
    score = score_matrix[uid]
    if user_blend_dict is not None and uid in user_blend_dict:
        proto_users, proto_weights = user_blend_dict[uid]
        score += np.matmul(proto_weights, score_matrix[proto_users])
    if score_adjustment_dict is not None and uid in score_adjustment_dict:
        adjust_idx, adjust_value = score_adjustment_dict[uid]
        score[adjust_idx] += adjust_value
    #mask the train items
    try:
        rated_items = np.array(list(rated_dict[uid]))
        #sheild the train items
        score[rated_items-user_num] = -(1<<10)
    except:
        rated_items = np.array([])

    y_pred = score  # (1, item_num)
    #get true，and transfer itemid into 0 as the start
    true_list = [x-user_num for x in candidate_dict[uid]]
    y_true = np.array([0.0]*item_num)
    y_true[true_list] = 1.0
    
    ground_true_num = len(true_list)
    precision, recall, ndcg, hit_ratio = [], [], [], []
    #Find the k-largest in O(N)
    topk_idx = np.argpartition(y_pred, -max_K)[-max_K:]
    #Sort the k-largest
    order = topk_idx[np.argsort(y_pred[topk_idx])[::-1]]
    recall_sort = np.take(y_true, order)
    for k in Ks:
        precision.append(precision_at_k(recall_sort, k))
        recall.append(recall_at_k(recall_sort, k, ground_true_num))
        ndcg.append(ndcg_at_k(recall_sort, k, true_list))
        hit_ratio.append(hit_at_k(recall_sort, k))
    
    return {'recall': np.array(recall), 'precision': np.array(precision),
            'ndcg': np.array(ndcg), 'hit_ratio': np.array(hit_ratio)}


def _build_score_adjustment_dict(score_adjustments, boost_weight):
    if score_adjustments is None or boost_weight <= 0.0:
        return None
    if len(score_adjustments) == 0:
        return None
    weight_col = "score_boost" if "score_boost" in score_adjustments.columns else None
    if weight_col is None:
        weight_col = "rcsa_weight" if "rcsa_weight" in score_adjustments.columns else None
    if weight_col is None:
        weight_col = "rcsa_confidence" if "rcsa_confidence" in score_adjustments.columns else None
    if weight_col is None:
        return None

    adjustment = {}
    frame = score_adjustments.loc[:, ["userid", "itemid", weight_col]].copy()
    frame["item_idx"] = frame["itemid"].astype(np.int64) - int(user_num)
    frame = frame[(frame["item_idx"] >= 0) & (frame["item_idx"] < int(item_num))]
    if frame.empty:
        return None
    for uid, group in frame.groupby("userid"):
        values = group[weight_col].to_numpy(dtype=np.float32) * float(boost_weight)
        indices = group["item_idx"].to_numpy(dtype=np.int64)
        adjustment[int(uid)] = (indices, values)
    return adjustment


def _build_user_blend_dict(user_blend, blend_weight):
    if user_blend is None or blend_weight <= 0.0:
        return None
    if len(user_blend) == 0:
        return None
    required = {"userid", "proto_userid", "blend_weight"}
    if not required.issubset(set(user_blend.columns)):
        return None
    blend = {}
    frame = user_blend.loc[:, ["userid", "proto_userid", "blend_weight"]].copy()
    frame = frame[(frame["userid"] >= 0) & (frame["userid"] < int(user_num))]
    frame = frame[(frame["proto_userid"] >= 0) & (frame["proto_userid"] < int(user_num))]
    if frame.empty:
        return None
    for uid, group in frame.groupby("userid"):
        proto_users = group["proto_userid"].to_numpy(dtype=np.int64)
        weights = group["blend_weight"].to_numpy(dtype=np.float32)
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            continue
        weights = weights / weight_sum * float(blend_weight)
        blend[int(uid)] = (proto_users, weights.astype(np.float32))
    return blend


def eval_model(
    model,
    loader,
    dtype='test',
    graph_rec=None,
    score_adjustments=None,
    score_adjustment_weight=0.0,
    user_blend=None,
    user_blend_weight=0.0,
):
    global score_matrix
    global rated_dict
    global candidate_dict
    global score_adjustment_dict
    global user_blend_dict
    global user_num
    global item_num

    result = {'precision': np.zeros(len(Ks)), 'recall': np.zeros(len(Ks)), 'ndcg': np.zeros(len(Ks)),
              'hit_ratio': np.zeros(len(Ks))}
    rated_dict, candidate_dict = loader.get_eval_data(dtype)
    rec_list = {}
    user_num = model.users
    item_num = model.items
    score_adjustment_dict = _build_score_adjustment_dict(score_adjustments, float(score_adjustment_weight))
    user_blend_dict = _build_user_blend_dict(user_blend, float(user_blend_weight))
    model.eval()
    with torch.no_grad():
        score_matrix = model.get_score_matrix(graph_rec)
        score_matrix = score_matrix.detach().cpu().numpy()       

    n_test_users = len(candidate_dict.keys())
        
    pool = multiprocessing.Pool(cores)
    batch_result = pool.map(test_one_user, candidate_dict.keys())
    pool.close()
    score_adjustment_dict = None
    user_blend_dict = None
    for re in batch_result:
            result['precision'] += re['precision']/n_test_users
            result['recall'] += re['recall']/n_test_users
            result['ndcg'] += re['ndcg']/n_test_users
            result['hit_ratio'] += re['hit_ratio']/n_test_users        
    return result
