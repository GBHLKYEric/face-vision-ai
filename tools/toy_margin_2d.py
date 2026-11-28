"""小实验: 把 8 个人的特征压到 2 维, 比较"没有间隔"和"ArcFace 间隔"训练出来的样子。

这是 ArcFace 论文里那张经典示意图的真实复现: 2 维特征归一化后都落在单位圆上,
一眼就能看出每个人占了多大一段弧、人与人之间有没有留空。
输入用老师模型的 512 维特征 (已经提好), 只训练一个 512 -> 2 的线性层 + 分类头,
两次训练的初始值、数据、步数完全相同, 唯一区别是间隔 m。

用法: python tools/toy_margin_2d.py   ->  outputs/train/toy_margin_2d.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facevision.paths import DATA, OUTPUTS  # noqa: E402
from facevision.training.losses import MarginSoftmax  # noqa: E402

NUM_IDS, STEPS, SCALE = 8, 400, 16.0


def pick_data(seed: int = 0):
    meta = np.load(DATA / "celeba" / "meta.npz", allow_pickle=False)
    labels = meta["labels"]
    counts = np.bincount(labels)
    ids = np.argsort(-counts, kind="stable")[:NUM_IDS]          # 图片最多的 8 个人
    teacher = np.load(DATA / "celeba" / "teacher_r50.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    xs, ys, is_test = [], [], []
    for k, i in enumerate(ids):
        idx = np.where(labels == i)[0]
        rng.shuffle(idx)
        n_test = len(idx) // 3                                   # 每人留 1/3 不参与训练
        xs.append(teacher[np.sort(idx)].astype(np.float32))
        order = np.argsort(idx)
        flag = np.zeros(len(idx), bool)
        flag[:n_test] = True
        is_test.append(flag[np.argsort(order)])
        ys += [k] * len(idx)
    return np.concatenate(xs), np.array(ys), np.concatenate(is_test)


def train(x, y, train_mask, margin: float, seed: int = 0):
    torch.manual_seed(seed)
    proj = torch.nn.Linear(512, 2)
    head = MarginSoftmax(2, NUM_IDS, s=SCALE, m2=margin)
    torch.nn.init.normal_(head.weight, std=1.0)
    opt = torch.optim.Adam(list(proj.parameters()) + list(head.parameters()), lr=0.01)
    xt, yt = torch.from_numpy(x[train_mask]), torch.from_numpy(y[train_mask])
    for _ in range(STEPS):
        loss, _ = head(proj(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        emb = torch.nn.functional.normalize(proj(torch.from_numpy(x)), dim=1).numpy()
        centers = torch.nn.functional.normalize(head.weight, dim=1).numpy()
    return emb, centers


def angles(v):
    return np.degrees(np.arctan2(v[:, 1], v[:, 0]))


def summarize(emb, centers, y, test_mask):
    """类内: 每个点到自己那个人的平均方向差多少度; 类间: 相邻两个人之间留了多少度的空隙。"""
    ang = angles(emb)
    tr = ~test_mask
    mean_dir = np.array([np.degrees(np.arctan2(emb[(y == k) & tr, 1].mean(), emb[(y == k) & tr, 0].mean()))
                         for k in range(NUM_IDS)])              # 每个人的中心方向 (只用训练点算)
    dev = np.abs((ang - mean_dir[y] + 180) % 360 - 180)
    order = np.argsort(mean_dir)
    gaps = []
    for a, b in zip(order, np.roll(order, -1)):
        d = (mean_dir[b] - mean_dir[a]) % 360                     # 两人中心相距多少度
        gaps.append(d - np.percentile(dev[y == a], 95) - np.percentile(dev[y == b], 95))
    pred = np.argmax(emb @ centers.T, axis=1)
    return {"intra_train_mean_deg": round(float(dev[tr].mean()), 2),
            "intra_test_mean_deg": round(float(dev[test_mask].mean()), 2),
            "mean_dir_deg": [round(float(a), 1) for a in mean_dir],
            "min_gap_deg": round(float(min(gaps)), 2), "mean_gap_deg": round(float(np.mean(gaps)), 2),
            "test_acc": round(float((pred[test_mask] == y[test_mask]).mean()), 4)}


def main():
    x, y, test_mask = pick_data()
    out = {"num_ids": NUM_IDS, "steps": STEPS, "scale": SCALE, "n_points": int(len(y)), "n_test": int(test_mask.sum())}
    for name, m in [("softmax", 0.0), ("arcface", 0.5)]:
        emb, centers = train(x, y, ~test_mask, m)
        out[name] = {"margin": m, "angle_deg": [round(float(a), 1) for a in angles(emb)],
                     "center_deg": [round(float(a), 1) for a in angles(centers)], **summarize(emb, centers, y, test_mask)}
        print(name, {k: v for k, v in out[name].items() if "intra" in k or "gap" in k or k == "test_acc"})
    out["label"] = y.tolist()
    out["is_test"] = test_mask.astype(int).tolist()
    path = OUTPUTS / "train" / "toy_margin_2d.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
