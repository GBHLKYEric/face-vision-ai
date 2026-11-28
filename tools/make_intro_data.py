"""给「入门版讲义」准备数据: 全部取自项目的真实实验结果, 写成 docs/teaching/intro/data.json。

    python tools/toy_margin_2d.py      # 先跑圆环小实验
    python tools/make_intro_data.py    # 再汇总
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facevision.align import norm_crop  # noqa: E402
from facevision.detector import SCRFD  # noqa: E402
from facevision.paths import DATA, OUTPUTS  # noqa: E402

OUT = ROOT / "docs" / "teaching" / "intro"
IMG = ROOT / "docs" / "teaching" / "img"


def jpg_uri(img_bgr, quality: int = 85) -> str:
    """把小图编码成 data URI 直接塞进 data.json, 页面不用再单独加载图片文件。"""
    import base64
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data: dict = {}

    # 1) LFW 6000 对的相似度 (乘 1000 取整, 升序), 给"自己选阈值"的直方图用
    z = np.load(OUTPUTS / "lfw" / "scores_arcface_r50.npz")
    s, same = z["scores"], z["issame"].astype(bool)
    data["lfw"] = {"same": sorted(int(round(v * 1000)) for v in s[same]),
                   "diff": sorted(int(round(v * 1000)) for v in s[~same])}
    res = json.loads((OUTPUTS / "lfw" / "result_arcface_r50.json").read_text(encoding="utf-8"))
    data["lfw"].update(official_acc=res["accuracy"], official_thr=res["threshold_cos"],
                       official_errors=res["num_errors_at_mean_threshold"])

    # 2) 自训练模型每一轮的 LFW 准确率
    hist = json.loads((ROOT / "runs" / "r18_arcface_kd" / "history.json").read_text())
    data["train"] = {"lfw": [h["lfw_acc"] for h in hist], "train_acc": [round(h["train_acc"] * 100, 1) for h in hist]}

    # 3) 量化前后
    dep = {d["variant"]: d for d in json.loads((OUTPUTS / "deploy" / "report.json").read_text(encoding="utf-8"))}
    f32, i8 = dep["r18 ONNX FP32"], dep["r18 ONNX INT8(静态)"]
    data["deploy"] = {"size": [f32["size_mb"], i8["size_mb"]], "ms": [f32["latency_ms"], i8["latency_ms"]],
                      "acc": [f32["lfw_acc"], i8["lfw_acc"]]}

    # 4) 一张真实人脸 (对齐后的灰度图): 16x16 给"像素放大镜", 64x64 给"量化"演示
    img = cv2.imread(str(DATA / "lfw" / "Colin_Powell" / "Colin_Powell_0001.jpg"))
    dets, kps = SCRFD().detect(img, max_num=1)
    face, _ = norm_crop(img, kps[0])
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    data["face16"] = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).flatten().tolist()
    data["face64"] = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).flatten().tolist()

    # 5) 卷积在真实人脸上的效果: 原图 / 模糊 / 竖直边缘 / 水平边缘
    g = gray.astype(np.float32)
    blur = cv2.blur(g, (5, 5))
    sx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) / 2
    sy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 2
    panels = [cv2.resize(np.clip(p, 0, 255).astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)
              for p in (g, blur, sx, sy)]
    sep = np.full((224, 6), 255, np.uint8)
    strip = np.hstack([panels[0], sep, panels[1], sep, panels[2], sep, panels[3]])
    cv2.imwrite(str(IMG / "intro_conv_face.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 6) 对齐前后: 原图上画 5 个点, 旁边放对齐结果
    vis = img.copy()
    for (x, y), c in zip(kps[0].astype(int), [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255)]):
        cv2.circle(vis, (int(x), int(y)), 4, c, -1)
    x1, y1, x2, y2 = dets[0][:4].astype(int)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
    pad = np.full((250, 12, 3), 255, np.uint8)
    cv2.imwrite(str(IMG / "intro_align.jpg"), np.hstack([vis, pad, cv2.resize(face, (250, 250))]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 7) 圆环小实验: 按 ArcFace 那张图里 8 个人在圆上的先后顺序给颜色编号,
    #    这样圆上相邻的两个人用的是调色板里相邻 (经过色盲测试) 的两种颜色
    toy = json.loads((OUTPUTS / "train" / "toy_margin_2d.json").read_text())
    order = {}
    for name in ("softmax", "arcface"):
        md = np.array(toy[name]["mean_dir_deg"])
        order[name] = [int(k) for k in np.argsort(md % 360)]
    slot = {pid: i for i, pid in enumerate(order["arcface"])}
    toy["slot"] = [slot[p] for p in range(len(slot))]
    data["toy"] = toy

    # 8) 首页流水线 + 第六章条形码: 三张人脸 (两张同一人, 一张别人) 的对齐图和 512 维特征
    from facevision.analyzer import FaceAnalyzer
    fa = FaceAnalyzer(modules=("recognition",))
    trio = []
    for name in ("Colin_Powell/Colin_Powell_0001", "Colin_Powell/Colin_Powell_0005", "Tony_Blair/Tony_Blair_0002"):
        im = cv2.imread(str(DATA / "lfw" / f"{name}.jpg"))
        f = fa.analyze(im, max_num=1)[0]
        crop, _ = norm_crop(im, f.kps)
        trio.append({"name": name.split("/")[1], "img": jpg_uri(crop), "emb": [round(float(v), 4) for v in f.embedding],
                     "bbox": [round(float(v), 1) for v in f.bbox], "kps": [[round(float(a), 1) for a in p] for p in f.kps]})
    e = np.array([t["emb"] for t in trio])
    data["trio"] = {"faces": trio, "cos_ab": round(float(e[0] @ e[1]), 4), "cos_ac": round(float(e[0] @ e[2]), 4)}
    data["photo"] = jpg_uri(img)                                   # Colin_Powell_0001 原图 250x250

    # 9) 检测器的原始候选框 (NMS 之前): 找一张有两张脸的 LFW 照片
    det_all = SCRFD(conf_thresh=0.2, nms_thresh=1.0)               # IoU 阈值设成 1 = 不做 NMS
    det_ref = SCRFD()                                              # 正常设置 (0.5, 0.4), 用来核对 JS 版 NMS
    for k in range(1, 145):
        p = DATA / "lfw" / "Tony_Blair" / f"Tony_Blair_{k:04d}.jpg"
        im = cv2.imread(str(p))
        ref, ref_kps = det_ref.detect(im)
        if len(ref) == 2 and min(r[2] - r[0] for r in ref) > 45:
            cand, _ = det_all.detect(im)
            data["nms"] = {"name": p.stem, "img": jpg_uri(im), "w": im.shape[1], "h": im.shape[0],
                           "cand": [[round(float(v), 1) for v in c[:4]] + [round(float(c[4]), 3)] for c in cand],
                           "ref": [[round(float(v), 1) for v in r[:4]] + [round(float(r[4]), 3)] for r in ref],
                           "ref_kps": [[[round(float(a), 1) for a in q] for q in kk] for kk in ref_kps]}
            break

    # 10) 对齐 / 贴纸演示用的彩色标准脸 (112x112)
    data["aligned"] = jpg_uri(face)

    # 11) 3DMM 捏脸: 68 个关键点的平均脸、前 3 个形状基、前 2 个表情基 (单位: 各自 1 个标准差)
    from facevision.face3d.tddfa import TDDFA3D
    t3 = TDDFA3D()
    mean = t3.u_base.reshape(3, -1, order="F")
    shp_sd, exp_sd = t3.param_std[12:15], t3.param_std[52:54]
    to3 = lambda col: col.reshape(3, -1, order="F")               # noqa: E731
    shp = [to3(t3.w_shp_base[:, i] * shp_sd[i]) for i in range(3)]
    exp = [to3(t3.w_exp_base[:, j] * exp_sd[j]) for j in range(2)]
    r3 = lambda a: [[round(float(v), 1) for v in row] for row in a]  # noqa: E731
    data["bfm"] = {"mean": r3(mean), "shape": [r3(s) for s in shp], "exp": [r3(x) for x in exp]}

    def describe(delta):
        """一个基向量 +2 个标准差时, 几个直观量各变了百分之多少 (用来给滑杆起名字)。"""
        def stats(m):
            width = np.linalg.norm(m[:2, 0] - m[:2, 16])
            height = np.linalg.norm(m[:2, 27] - m[:2, 8])
            mouth = np.linalg.norm(m[:2, 62] - m[:2, 66])
            nose = m[2, 30] - m[2, [0, 16]].mean()
            return np.array([width, height, mouth, nose])
        a, b = stats(mean), stats(mean + 2 * delta)
        return dict(zip(["脸宽%", "脸长%", "张嘴(绝对)", "鼻高%"],
                        [round(float(v), 1) for v in [(b[0] / a[0] - 1) * 100, (b[1] / a[1] - 1) * 100,
                                                       b[2] - a[2], (b[3] / a[3] - 1) * 100]]))
    for i, s in enumerate(shp):
        print("形状", i + 1, describe(s))
    for j, x in enumerate(exp):
        print("表情", j + 1, describe(x))

    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

    # 打印几个要写进正文的数字, 写讲义时直接照抄这里
    ss, dd = np.array(data["lfw"]["same"]) / 1000, np.array(data["lfw"]["diff"]) / 1000
    thr = res["threshold_cos"]
    print("官方阈值", thr, "拒识(同一人被判不同)", int((ss <= thr).sum()), "误识(不同人被判相同)", int((dd > thr).sum()))
    print("同一人相似度: 中位数 %.3f, 最小 %.3f; 不同人: 中位数 %.3f, 最大 %.3f" % (np.median(ss), ss.min(), np.median(dd), dd.max()))
    print("夹角: 阈值 %.1f 度, 同一人中位数 %.1f 度, 不同人中位数 %.1f 度" % (
        np.degrees(np.arccos(thr)), np.degrees(np.arccos(np.median(ss))), np.degrees(np.arccos(np.median(dd)))))
    print("face16 左上角 4x4:", np.array(data["face16"]).reshape(16, 16)[:4, :4].tolist())
    print("训练曲线", data["train"]["lfw"])
    print("量化", data["deploy"])
    print("圆环: 8 个人在圆上的顺序 softmax", order["softmax"], "arcface", order["arcface"])
    print("三张脸 cos(同一人)=%.4f cos(不同人)=%.4f" % (data["trio"]["cos_ab"], data["trio"]["cos_ac"]))
    n = data.get("nms")
    print("NMS 图", n and n["name"], "候选框", n and len(n["cand"]), "参考结果", n and n["ref"])
    print("data.json KB", round((OUT / "data.json").stat().st_size / 1024, 1))


if __name__ == "__main__":
    main()
