/* 入门版讲义的交互可视化。
 * 数据来自 window.FVDATA (由 tools/make_intro_data.py 生成), 全部是本项目的真实结果。
 * 页面里每个 <div class="viz" data-widget="名字"> 在加载时画出来; 窗口宽度变化、切换深浅色时会重画。
 */
(function () {
  "use strict";
  var D = window.FVDATA || {};
  var W = {};       // 名字 -> 初始化函数
  var live = [];    // 已初始化的 {root, draw}

  /* ===================== 小工具 ===================== */
  function tok(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function colors() {
    var s = [];
    for (var i = 1; i <= 8; i++) s.push(tok("--s" + i));
    return {
      ink: tok("--ink"), muted: tok("--muted"), line: tok("--line"), line2: tok("--line2"), surface: tok("--surface"),
      bg: tok("--bg"), violet: tok("--violet"), green: tok("--green"), amber: tok("--amber"), grid: tok("--grid"),
      axis: tok("--axis"), neg: tok("--div-neg"), pos: tok("--div-pos"), mid: tok("--div-mid"), s: s
    };
  }
  function el(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function fit(cv, w, h) {
    var r = window.devicePixelRatio || 1;
    cv.style.width = w + "px"; cv.style.height = h + "px";
    cv.width = Math.round(w * r); cv.height = Math.round(h * r);
    var g = cv.getContext("2d");
    g.setTransform(r, 0, 0, r, 0, 0);
    g.lineCap = "round"; g.lineJoin = "round";
    return g;
  }
  function font(px, weight) {
    return (weight || "400") + " " + px + "px " + getComputedStyle(document.body).fontFamily;
  }
  function rgb(h) {
    h = h.replace("#", "");
    if (h.length === 3) h = h.split("").map(function (c) { return c + c; }).join("");
    var n = parseInt(h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function mix(a, b, t) {
    var A = rgb(a), B = rgb(b);
    return "rgb(" + [0, 1, 2].map(function (i) { return Math.round(A[i] + (B[i] - A[i]) * t); }).join(",") + ")";
  }
  function alpha(hex, a) { var c = rgb(hex); return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")"; }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function f(v, d) { return Number(v).toFixed(d); }
  function deg(r) { return r * 180 / Math.PI; }
  function rad(d) { return d * Math.PI / 180; }
  function loadImg(src, onload) { var im = new Image(); im.onload = onload; im.src = src; return im; }
  function hash01(i) { var x = Math.sin(i * 12.9898 + 78.233) * 43758.5453; return x - Math.floor(x); }
  function reduced() { return window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches; }
  function avail(root, max) { return Math.max(200, Math.min(root.clientWidth || 320, max)); }

  function controls(root) { return el("div", "ctls", root); }
  function slider(box, id, label, min, max, step, value, fmt, on) {
    var wrap = el("div", "ctl", box);
    var lab = el("label", "", wrap, label); lab.htmlFor = id;
    var inp = el("input", "", wrap);
    inp.type = "range"; inp.id = id; inp.min = min; inp.max = max; inp.step = step; inp.value = value;
    var out = el("output", "", wrap); out.htmlFor = id; out.textContent = fmt(+inp.value);
    inp.addEventListener("input", function () { out.textContent = fmt(+inp.value); on(+inp.value); });
    return { get: function () { return +inp.value; }, set: function (v) { inp.value = v; out.textContent = fmt(+inp.value); } };
  }
  /* 一组按钮。pressed 给定时是"单选"按钮组, 否则是普通动作按钮 */
  function buttons(box, labels, on, pressed) {
    var g = el("div", "btns", box);
    g.setAttribute("role", "group");
    var bs = labels.map(function (t, i) {
      var b = el("button", "", g, t);
      b.type = "button";
      if (pressed !== undefined) b.setAttribute("aria-pressed", String(i === pressed));
      b.addEventListener("click", function () {
        if (pressed !== undefined) bs.forEach(function (x, j) { x.setAttribute("aria-pressed", String(j === i)); });
        on(i);
      });
      return b;
    });
    return bs;
  }
  function press(bs, i) { bs.forEach(function (x, j) { x.setAttribute("aria-pressed", String(j === i)); }); }
  function readout(root) { var r = el("div", "readout", root); r.setAttribute("aria-live", "polite"); return r; }
  function legend(root, items) {
    var lg = el("div", "legend", root);
    items.forEach(function (it) {
      var s = el("span", "", lg);
      var sw = el("i", it.line ? "ln" : "", s);
      sw.dataset.c = it.c;
      s.appendChild(document.createTextNode(it.t));
    });
    return function paint(C) {   // 颜色要跟着深浅色主题变, 所以每次重画时刷新
      lg.querySelectorAll("i").forEach(function (i) { i.style.background = C.s[+i.dataset.c] || C[i.dataset.c]; });
    };
  }
  function tooltip(root) {
    var t = el("div", "tip", root); t.hidden = true;
    return {
      show: function (cv, x, y, html) {
        var a = cv.getBoundingClientRect(), b = root.getBoundingClientRect();
        t.innerHTML = html; t.hidden = false;
        t.style.left = clamp(a.left - b.left + x, 60, b.width - 60) + "px";
        t.style.top = (a.top - b.top + y) + "px";
      },
      hide: function () { t.hidden = true; }
    };
  }
  function pointer(cv, h) {
    var down = false;
    function pos(e) { var r = cv.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }
    cv.addEventListener("pointerdown", function (e) {
      var p = pos(e);
      if (h.down && h.down(p.x, p.y) !== false) { down = true; try { cv.setPointerCapture(e.pointerId); } catch (_) {} e.preventDefault(); }
    });
    cv.addEventListener("pointermove", function (e) { var p = pos(e); if (h.move) h.move(p.x, p.y, down); });
    cv.addEventListener("pointerup", function () { if (down) { down = false; if (h.up) h.up(); } });
    cv.addEventListener("pointercancel", function () { down = false; });
    cv.addEventListener("pointerleave", function () { if (!down && h.leave) h.leave(); });
  }
  function register(root, draw) { live.push({ root: root, draw: draw }); draw(); }

  /* 画折线图/直方图用的坐标框 */
  function frame(w, h, m, xr, yr) {
    return {
      w: w, h: h, m: m,
      x: function (v) { return m.l + (v - xr[0]) / (xr[1] - xr[0]) * (w - m.l - m.r); },
      y: function (v) { return h - m.b - (v - yr[0]) / (yr[1] - yr[0]) * (h - m.t - m.b); },
      ix: function (px) { return xr[0] + (px - m.l) / (w - m.l - m.r) * (xr[1] - xr[0]); }
    };
  }
  function axes(g, F, C, xt, yt, xfmt, yfmt, xlabel, ylabel) {
    g.lineWidth = 1; g.font = font(11); g.fillStyle = C.muted;
    yt.forEach(function (v) {
      var y = Math.round(F.y(v)) + 0.5;
      g.strokeStyle = C.grid; g.beginPath(); g.moveTo(F.m.l, y); g.lineTo(F.w - F.m.r, y); g.stroke();
      g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(yfmt(v), F.m.l - 6, y);
    });
    xt.forEach(function (v) {
      g.textAlign = "center"; g.textBaseline = "top"; g.fillText(xfmt(v), F.x(v), F.h - F.m.b + 6);
    });
    var by = Math.round(F.h - F.m.b) + 0.5;
    g.strokeStyle = C.axis; g.beginPath(); g.moveTo(F.m.l, by); g.lineTo(F.w - F.m.r, by); g.stroke();
    if (xlabel) { g.textAlign = "right"; g.textBaseline = "top"; g.fillText(xlabel, F.w - F.m.r, F.h - F.m.b + 23); }   // 刻度下面单独一行
    if (ylabel) { g.textAlign = "left"; g.textBaseline = "top"; g.fillText(ylabel, 2, 0); }
  }
  function dot(g, x, y, r, fill, ring) {
    g.beginPath(); g.arc(x, y, r + 2, 0, 2 * Math.PI); g.fillStyle = ring; g.fill();
    g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fillStyle = fill; g.fill();
  }
  function divColor(v, C) {   // 发散色: 负数蓝、正数红、0 是中性灰
    var t = clamp(v / 0.09, -1, 1);   // 512 维单位向量的分量大多在 ±0.1 以内
    return t < 0 ? mix(C.mid, C.neg, -t) : mix(C.mid, C.pos, t);
  }
  function drawCode(g, emb, x, y, w, C) {   // 512 个数画成 16 行 x 32 列的小方块
    var cols = 32, cell = w / cols;
    for (var i = 0; i < emb.length; i++) {
      g.fillStyle = divColor(emb[i], C);
      g.fillRect(x + (i % cols) * cell, y + Math.floor(i / cols) * cell, Math.max(1, cell - 1), Math.max(1, cell - 1));
    }
    return 16 * cell;
  }
  function arrow(g, x1, y1, x2, y2, color, wdt) {
    var a = Math.atan2(y2 - y1, x2 - x1), hl = 10;
    g.strokeStyle = color; g.fillStyle = color; g.lineWidth = wdt || 2.5;
    g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2 - Math.cos(a) * 4, y2 - Math.sin(a) * 4); g.stroke();
    g.beginPath(); g.moveTo(x2, y2);
    g.lineTo(x2 - hl * Math.cos(a - 0.4), y2 - hl * Math.sin(a - 0.4));
    g.lineTo(x2 - hl * Math.cos(a + 0.4), y2 - hl * Math.sin(a + 0.4));
    g.closePath(); g.fill();
  }
  var TEMPLATE = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

  /* ===================== 总览: 一张照片进来发生了什么 ===================== */
  W.pipeline = function (root) {
    var T = D.trio, A = T.faces[0], B = T.faces[1], Cc = T.faces[2];
    var step = 0, draw;
    var redraw = function () { if (draw) draw(); };
    var im = { photo: loadImg(D.photo, redraw), a: loadImg(A.img, redraw), b: loadImg(B.img, redraw), c: loadImg(Cc.img, redraw) };
    var S = [
      ["1 原图", "电脑拿到的是一张 250×250 的彩色照片。在电脑眼里它就是 250×250×3 = 187500 个 0～255 之间的数字（第一章）。"],
      ["2 找脸", "检测器在照片里画出人脸框（紫色），再标出 5 个关键点：两只眼睛、鼻尖、两个嘴角（第四章）。"],
      ["3 摆正", "按 5 个点把脸转正、缩放，变成 112×112 的标准脸：每个人的眼睛、鼻子都落在同样的位置（第五章）。"],
      ["4 变成 512 个数", "识别网络把标准脸变成 512 个数。右边每个小方块就是一个数：蓝色是负数，红色是正数，颜色越深离 0 越远（第六章）。"],
      ["5 比一比", "比较两组数字有多“同向”：同一个人的两张照片得分 " + f(T.cos_ab, 2) + "，换成另一个人只有 " + f(T.cos_ac, 2) +
        "。分数超过 0.24 就判为同一个人（第六、九章）。"]
    ];
    var box = controls(root);
    buttons(box, S.map(function (s) { return s[0]; }), function (i) { step = i; draw(); }, 0);
    var cv = el("canvas", "", root); cv.setAttribute("role", "img");
    var note = readout(root);
    function layout(w) {   // 第 5 步: 宽屏时文字放在色块右边, 手机上放在色块上面
      var ch = Math.min(96, Math.floor((w - 12) / 3)), wide = w >= 3 * ch + 12 + 210;
      return { ch: ch, wide: wide, rowH: wide ? ch + 14 : ch + 36 };
    }
    draw = function () {
      var C = colors(), w = avail(root, 720), L = layout(w);
      var h = step === 4 ? 3 * L.rowH : 260;
      var g = fit(cv, w, h);
      g.clearRect(0, 0, w, h);
      g.font = font(12); g.fillStyle = C.muted; g.textBaseline = "top";
      if (step <= 1) {
        var s = Math.min(240, h - 10), x0 = (w - s) / 2, k = s / 250;
        if (im.photo.complete) g.drawImage(im.photo, x0, 5, s, s);
        if (step === 1) {
          var bb = A.bbox;
          g.strokeStyle = C.violet; g.lineWidth = 3;
          g.strokeRect(x0 + bb[0] * k, 5 + bb[1] * k, (bb[2] - bb[0]) * k, (bb[3] - bb[1]) * k);
          A.kps.forEach(function (p, i) { dot(g, x0 + p[0] * k, 5 + p[1] * k, 4, C.s[i], "#ffffff"); });
        }
      } else if (step === 2) {
        var s2 = Math.min(180, (w - 70) / 2), k2 = s2 / 250, y0 = (h - s2) / 2, xa = (w - 2 * s2 - 60) / 2;
        if (im.photo.complete) g.drawImage(im.photo, xa, y0, s2, s2);
        g.strokeStyle = C.violet; g.lineWidth = 2;
        g.strokeRect(xa + A.bbox[0] * k2, y0 + A.bbox[1] * k2, (A.bbox[2] - A.bbox[0]) * k2, (A.bbox[3] - A.bbox[1]) * k2);
        arrow(g, xa + s2 + 12, h / 2, xa + s2 + 48, h / 2, C.muted, 2);
        if (im.a.complete) g.drawImage(im.a, xa + s2 + 60, y0, s2, s2);
        TEMPLATE.forEach(function (p, i) { dot(g, xa + s2 + 60 + p[0] / 112 * s2, y0 + p[1] / 112 * s2, 3.5, C.s[i], "#ffffff"); });
        g.fillText("原照片 250×250", xa, y0 + s2 + 4);
        g.fillText("标准脸 112×112", xa + s2 + 60, y0 + s2 + 4);
      } else if (step === 3) {
        var fs = Math.min(150, w * 0.28), gw = Math.min(w - fs - 30, 440);
        var gx = fs + 24 + Math.max(0, (w - fs - 24 - gw) / 2), y1 = (h - fs) / 2;
        if (im.a.complete) g.drawImage(im.a, gx - fs - 24, y1, fs, fs);
        var gh = drawCode(g, A.emb, gx, (h - gw / 2) / 2, gw, C);
        g.fillStyle = C.muted; g.fillText("512 个数（16 行 × 32 列）", gx, (h - gw / 2) / 2 + gh + 6);
      } else {
        var rows = [[im.a, A, "照片 A"], [im.b, B, "照片 B（同一个人）"], [im.c, Cc, "照片 C（另一个人）"]];
        rows.forEach(function (r, i) {
          var ch = L.ch, y = i * L.rowH + (L.wide ? 4 : 24);
          if (r[0].complete) g.drawImage(r[0], 0, y, ch, ch);
          drawCode(g, r[1].emb, ch + 12, y, 2 * ch, C);
          var sub = i ? "和 A 的相似度 " + f(i === 1 ? T.cos_ab : T.cos_ac, 2) : "拿它当标准";
          g.textAlign = "left"; g.textBaseline = "middle";
          if (L.wide) {
            var tx = 3 * ch + 26;
            g.fillStyle = C.ink; g.font = font(13, "600"); g.fillText(r[2], tx, y + ch / 2 - 10);
            g.fillStyle = C.muted; g.font = font(12); g.fillText(sub, tx, y + ch / 2 + 10);
          } else {
            g.fillStyle = C.ink; g.font = font(13, "600"); g.fillText(r[2], 0, y - 12);
            var tw = g.measureText(r[2]).width;
            g.fillStyle = C.muted; g.font = font(12); g.fillText(sub, tw + 10, y - 12);
          }
        });
      }
      cv.setAttribute("aria-label", S[step][0] + "：" + S[step][1]);
      note.textContent = S[step][1];
    };
    register(root, draw);
  };

  /* ===================== 第一章: 像素放大镜 ===================== */
  W.pixels = function (root) {
    var f16 = D.face16, f64 = D.face64, mode = 1, hi = [7, 5];
    var box = controls(root);
    buttons(box, ["左边：16×16 马赛克", "左边：64×64 清楚一点"], function (i) { mode = i; draw(); }, 1);
    var row = el("div", "row2", root), p1 = el("div", "", row), p2 = el("div", "", row);
    el("p", "ptitle", p1, "你看到的（放大后的照片）");
    var c1 = el("canvas", "", p1); c1.setAttribute("role", "img"); c1.setAttribute("aria-label", "对齐后的人脸灰度图");
    el("p", "ptitle", p2, "电脑看到的（16×16 个亮度数字）");
    var c2 = el("canvas", "", p2); c2.setAttribute("role", "img"); c2.setAttribute("aria-label", "16×16 的亮度数字表");
    var out = readout(root);
    function size(p) { return Math.max(200, Math.min(p.clientWidth || 300, 336)); }
    function draw() {
      var C = colors(), s1 = size(p1), s2 = size(p2);
      var g = fit(c1, s1, s1), i, j, v;
      if (mode === 0) {
        var c = s1 / 16;
        for (i = 0; i < 16; i++) for (j = 0; j < 16; j++) {
          v = f16[i * 16 + j]; g.fillStyle = "rgb(" + v + "," + v + "," + v + ")"; g.fillRect(j * c, i * c, c + 0.5, c + 0.5);
        }
      } else {
        var c4 = s1 / 64;
        for (i = 0; i < 64; i++) for (j = 0; j < 64; j++) {
          v = f64[i * 64 + j]; g.fillStyle = "rgb(" + v + "," + v + "," + v + ")"; g.fillRect(j * c4, i * c4, c4 + 0.5, c4 + 0.5);
        }
      }
      g.strokeStyle = C.violet; g.lineWidth = 3;
      g.strokeRect(hi[1] * s1 / 16, hi[0] * s1 / 16, s1 / 16, s1 / 16);
      var g2 = fit(c2, s2, s2), cc = s2 / 16;
      g2.font = font(Math.max(8, Math.floor(cc * 0.38)), "600"); g2.textAlign = "center"; g2.textBaseline = "middle";
      for (i = 0; i < 16; i++) for (j = 0; j < 16; j++) {
        v = f16[i * 16 + j];
        g2.fillStyle = "rgb(" + v + "," + v + "," + v + ")"; g2.fillRect(j * cc, i * cc, cc - 1, cc - 1);
        g2.fillStyle = v < 128 ? "#ffffff" : "#000000";
        g2.fillText(String(v), j * cc + cc / 2, i * cc + cc / 2 + 0.5);
      }
      g2.strokeStyle = C.violet; g2.lineWidth = 3;
      g2.strokeRect(hi[1] * cc, hi[0] * cc, cc - 1, cc - 1);
      v = f16[hi[0] * 16 + hi[1]];
      out.innerHTML = "第 " + (hi[0] + 1) + " 行、第 " + (hi[1] + 1) + " 列这一格的亮度是 <b>" + v + "</b>（0 是纯黑，255 是纯白）。" +
        (mode === 1 ? "左边的紫框里有 4×4 = 16 个更小的像素，右边那一格的数差不多就是它们的平均值。" : "") +
        "把鼠标移到任意一格上（手机上点一下）看看它的数字。";
    }
    function pick(cv, x, y) {
      var s = parseFloat(cv.style.width);
      hi = [clamp(Math.floor(y / s * 16), 0, 15), clamp(Math.floor(x / s * 16), 0, 15)];
      draw();
    }
    [c1, c2].forEach(function (cv) {
      pointer(cv, { down: function (x, y) { pick(cv, x, y); return false; }, move: function (x, y) { pick(cv, x, y); } });
    });
    register(root, draw);
  };

  /* ===================== 第二章: 卷积实验室 ===================== */
  W.conv = function (root) {
    var img = D.face64, N = 64;
    var K = [
      { k: [1, 1, 1, 1, 1, 1, 1, 1, 1].map(function (v) { return v / 9; }), show: function (v) { return v; },
        note: "九个数取平均：每个点都和邻居“拉平”，图变糊，噪点被抹掉。", name: "模糊" },
      { k: [-1, 0, 1, -1, 0, 1, -1, 0, 1], show: function (v) { return Math.abs(v) / 2; },
        note: "右边一列减左边一列：左右亮度差得越多，结果越大，竖着的边缘（脸的轮廓、鼻梁两侧）就亮了。", name: "找竖线" },
      { k: [-1, -1, -1, 0, 0, 0, 1, 1, 1], show: function (v) { return Math.abs(v) / 2; },
        note: "下面一行减上面一行：横着的边缘（眉毛、眼睛、嘴唇）亮了。", name: "找横线" },
      { k: [0, -1, 0, -1, 5, -1, 0, -1, 0], show: function (v) { return v; },
        note: "中间乘 5 再减去上下左右 4 个邻居：和邻居不一样的地方被放大，图看起来更清楚。", name: "锐化" }
    ];
    var ki = 1, pos = [29, 19], scan = null, timer = 0, outv = null;   // 默认放在左眼的眼角: 竖直边缘最强的地方之一
    var box = controls(root);
    var kb = buttons(box, K.map(function (k) { return k.name; }), function (i) { ki = i; compute(); draw(); }, ki);
    buttons(box, ["一格一格扫一遍"], function () { start(); });
    var row = el("div", "row2 tight", root), p1 = el("div", "", row), p2 = el("div", "", row);
    el("p", "ptitle", p1, "输入：拖动紫框");
    var c1 = el("canvas", "drag", p1); c1.setAttribute("role", "img"); c1.setAttribute("aria-label", "输入的人脸和 3×3 窗口");
    el("p", "ptitle", p2, "输出：每格算出一个数");
    var c2 = el("canvas", "", p2); c2.setAttribute("role", "img"); c2.setAttribute("aria-label", "卷积结果");
    var calc = el("div", "calc", root);
    var out = readout(root);
    function compute() {
      outv = new Float32Array(N * N);
      var k = K[ki].k;
      for (var i = 1; i < N - 1; i++) for (var j = 1; j < N - 1; j++) {
        var s = 0;
        for (var a = -1; a <= 1; a++) for (var b = -1; b <= 1; b++) s += img[(i + a) * N + j + b] * k[(a + 1) * 3 + b + 1];
        outv[i * N + j] = s;
      }
    }
    function size(p) { return Math.max(120, Math.min(p.clientWidth || 300, 300)); }
    function draw() {
      var C = colors(), s1 = size(p1), c = s1 / N, i, j, v;
      var g = fit(c1, s1, s1);
      for (i = 0; i < N; i++) for (j = 0; j < N; j++) {
        v = img[i * N + j]; g.fillStyle = "rgb(" + v + "," + v + "," + v + ")"; g.fillRect(j * c, i * c, c + 0.5, c + 0.5);
      }
      var p = scan || pos;
      g.strokeStyle = C.violet; g.lineWidth = 2.5; g.strokeRect((p[1] - 1) * c, (p[0] - 1) * c, 3 * c, 3 * c);
      var g2 = fit(c2, s1, s1);
      g2.fillStyle = "#000000"; g2.fillRect(0, 0, s1, s1);
      var lim = scan ? scan[0] * N + scan[1] : N * N;
      for (i = 1; i < N - 1; i++) for (j = 1; j < N - 1; j++) {
        if (i * N + j > lim) break;
        v = Math.round(clamp(K[ki].show(outv[i * N + j]), 0, 255));
        g2.fillStyle = "rgb(" + v + "," + v + "," + v + ")"; g2.fillRect(j * c, i * c, c + 0.5, c + 0.5);
      }
      g2.strokeStyle = C.violet; g2.lineWidth = 2.5; g2.strokeRect(p[1] * c, p[0] * c, c, c);
      // 计算过程: 窗口里的 9 个数 x 模板 = 9 个乘积, 加起来
      var k = K[ki].k, win = [], prod = [], sum = 0;
      for (var a = -1; a <= 1; a++) for (var b = -1; b <= 1; b++) {
        var pv = img[(p[0] + a) * N + p[1] + b], kv = k[(a + 1) * 3 + b + 1];
        win.push(pv); prod.push(pv * kv); sum += pv * kv;
      }
      function tbl(cap, arr, fmt) {
        var h = "<div><span class=\"cap\">" + cap + "</span><table>";
        for (var r = 0; r < 3; r++) {
          h += "<tr>";
          for (var q = 0; q < 3; q++) h += "<td>" + fmt(arr[r * 3 + q]) + "</td>";
          h += "</tr>";
        }
        return h + "</table></div>";
      }
      var kf = function (x) { return ki === 0 ? "1/9" : String(x); };
      var pf = function (x) { return ki === 0 ? f(x, 1) : String(Math.round(x)); };
      calc.innerHTML = tbl("窗口里的 9 个亮度", win, String) + "<span class=\"op\">×</span>" + tbl("模板（卷积核）", k, kf) +
        "<span class=\"op\">=</span>" + tbl("对应相乘", prod, pf) + "<span class=\"op\">→</span>" +
        "<div><span class=\"cap\">9 个数加起来</span><b style=\"font-size:18px\">" + f(sum, ki === 0 ? 1 : 0) + "</b></div>";
      out.innerHTML = K[ki].note + " 现在窗口中心在第 " + p[0] + " 行第 " + p[1] + " 列，算出来是 <b>" + f(sum, ki === 0 ? 1 : 0) +
        "</b>，它就是右图紫色小格的亮度" + (ki === 1 || ki === 2 ? "（取绝对值再除以 2，免得超过 255）" : "") + "。";
    }
    function stop() { if (timer) { cancelAnimationFrame(timer); timer = 0; } scan = null; }
    function start() {
      stop();
      if (reduced()) { draw(); return; }
      scan = [1, 1];
      var tick = function () {
        for (var n = 0; n < 48; n++) {
          scan[1]++;
          if (scan[1] > N - 2) { scan[1] = 1; scan[0]++; }
          if (scan[0] > N - 2) { pos = [N - 2, N - 2]; stop(); draw(); return; }
        }
        draw(); timer = requestAnimationFrame(tick);
      };
      timer = requestAnimationFrame(tick);
    }
    pointer(c1, {
      down: function (x, y) { stop(); move(x, y); },
      move: function (x, y, d) { if (d) move(x, y); }
    });
    function move(x, y) {
      var s = parseFloat(c1.style.width);
      pos = [clamp(Math.floor(y / s * N), 1, N - 2), clamp(Math.floor(x / s * N), 1, N - 2)];
      draw();
    }
    compute();
    press(kb, ki);
    register(root, draw);
  };

  /* ===================== 第三章: 梯度下降 (下山) ===================== */
  W.descent = function (root) {
    var w0 = -2, eta = 0.3, path = [w0];
    var L = function (w) { return 0.5 * (w - 3) * (w - 3) + 1; };   // 损失函数, 最低点在 w = 3
    var box = controls(root);
    var sl = slider(box, "gd-eta", "步子大小（学习率 η）", 0.05, 2.3, 0.05, eta, function (v) { return f(v, 2); },
      function (v) { eta = v; path = [w0]; draw(); });
    buttons(box, ["走一步", "连走 10 步", "回到起点"], function (i) {
      if (i === 2) path = [w0];
      else for (var n = 0; n < (i ? 10 : 1); n++) {
        var w = path[path.length - 1];
        if (Math.abs(w) > 1e6) break;
        path.push(w - eta * (w - 3));
      }
      draw();
    });
    var cv = el("canvas", "", root); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "损失曲线和每一步的位置");
    var out = readout(root);
    function draw() {
      var C = colors(), w = avail(root, 680), h = 274;
      var g = fit(cv, w, h), F = frame(w, h, { l: 40, r: 12, t: 16, b: 44 }, [-4, 10], [0, 26]);
      axes(g, F, C, [-4, -2, 0, 2, 4, 6, 8, 10], [0, 5, 10, 15, 20, 25], String, String, "参数 w", "损失（错得多离谱）");
      g.strokeStyle = C.s[0]; g.lineWidth = 2; g.beginPath();
      for (var x = -4; x <= 10.001; x += 0.05) { var px = F.x(x), py = F.y(L(x)); if (x === -4) g.moveTo(px, py); else g.lineTo(px, py); }
      g.stroke();
      // 走过的路
      g.save(); g.beginPath(); g.rect(F.m.l, F.m.t, w - F.m.l - F.m.r, h - F.m.t - F.m.b); g.clip();
      g.strokeStyle = alpha(C.s[1], 0.6); g.lineWidth = 1.5; g.beginPath();
      path.forEach(function (p, i) { var px = F.x(p), py = F.y(L(p)); if (i) g.lineTo(px, py); else g.moveTo(px, py); });
      g.stroke();
      path.forEach(function (p, i) { if (i < path.length - 1) dot(g, F.x(p), F.y(L(p)), 4, C.s[1], C.surface); });
      var cur = path[path.length - 1];
      if (Math.abs(cur) < 50) {   // 当前位置的切线 = 坡度
        var sl2 = cur - 3, dx = 1.3;
        g.strokeStyle = C.muted; g.lineWidth = 1.5; g.beginPath();
        g.moveTo(F.x(cur - dx), F.y(L(cur) - sl2 * dx)); g.lineTo(F.x(cur + dx), F.y(L(cur) + sl2 * dx)); g.stroke();
        dot(g, F.x(cur), F.y(L(cur)), 6, C.violet, C.surface);
      }
      g.restore();
      g.font = font(11); g.fillStyle = C.muted; g.textAlign = "center"; g.textBaseline = "top";
      g.fillText("谷底 w = 3", F.x(3), F.y(1) + 8);
      var n = path.length - 1, msg;
      if (eta < 0.999) msg = "步子偏小：一步步稳稳靠近谷底。每走一步，离谷底的距离都乘上 1 − η = " + f(1 - eta, 2) + "。";
      else if (eta < 1.001) msg = "η = 1：一步就走到谷底（这个山坡刚好是这样，现实里很少见）。";
      else if (eta < 1.999) msg = "步子偏大：在谷底两边来回跳，但越跳越近（距离每步乘 " + f(1 - eta, 2) + "，是个负数，所以会换边）。";
      else if (eta < 2.001) msg = "η = 2：永远在两个点之间来回跳，停不下来。";
      else msg = "步子太大：越跳越远，训练“炸”了。真实训练里看到损失突然变成很大的数，常常就是这个原因。";
      out.innerHTML = (n ? "第 " + n + " 步：" : "起点：") + "w = <b>" + (Math.abs(cur) < 1e5 ? f(cur, 3) : "∞") + "</b>，坡度 = w − 3 = " +
        (Math.abs(cur) < 1e5 ? f(cur - 3, 3) : "∞") + "，损失 = " + (Math.abs(cur) < 1e5 ? f(L(cur), 3) : "∞") + "。<br>" + msg;
      sl.set(eta);
    }
    register(root, draw);
  };

  /* ===================== 第四章: IoU 游乐场 ===================== */
  W.iou = function (root) {
    var G = 20, A = { x: 3, y: 2, w: 6, h: 6 }, B = { x: 6, y: 5, w: 6, h: 6 }, drag = null, off = [0, 0];
    var box = controls(root);
    buttons(box, ["完全重合", "错开 1 格", "斜着错开一半", "完全分开"], function (i) {
      B = [{ x: A.x, y: A.y }, { x: A.x + 1, y: A.y }, { x: A.x + 3, y: A.y + 3 }, { x: A.x + 8, y: A.y }][i];
      B.w = 6; B.h = 6;
      B.x = Math.min(B.x, cols - B.w);   // 手机上格子少, 别让方框跑出画面
      draw();
    });
    var cv = el("canvas", "drag", root); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "两个可拖动的方框和它们的重叠部分");
    var out = readout(root);
    var cols = 24, rows = 12;
    function draw() {
      var C = colors(), w = avail(root, 24 * G), h = rows * G;
      cols = Math.floor(w / G);
      [A, B].forEach(function (b) { b.x = clamp(b.x, 0, cols - b.w); });
      var g = fit(cv, cols * G, h);
      g.strokeStyle = C.grid; g.lineWidth = 1;
      for (var i = 0; i <= cols; i++) { g.beginPath(); g.moveTo(i * G + 0.5, 0); g.lineTo(i * G + 0.5, h); g.stroke(); }
      for (var j = 0; j <= rows; j++) { g.beginPath(); g.moveTo(0, j * G + 0.5); g.lineTo(cols * G, j * G + 0.5); g.stroke(); }
      [[A, C.s[0], "A"], [B, C.s[1], "B"]].forEach(function (r) {
        var b = r[0];
        g.fillStyle = alpha(r[1], 0.12); g.fillRect(b.x * G, b.y * G, b.w * G, b.h * G);
        g.strokeStyle = r[1]; g.lineWidth = 2.5; g.strokeRect(b.x * G, b.y * G, b.w * G, b.h * G);
        g.fillStyle = C.ink; g.font = font(13, "700"); g.textAlign = "left"; g.textBaseline = "top";
        g.fillText(r[2], b.x * G + 6, b.y * G + 4);
      });
      var ix = Math.max(0, Math.min(A.x + A.w, B.x + B.w) - Math.max(A.x, B.x));
      var iy = Math.max(0, Math.min(A.y + A.h, B.y + B.h) - Math.max(A.y, B.y));
      var inter = ix * iy, ua = A.w * A.h + B.w * B.h - inter, iou = inter / ua;
      if (inter) {
        g.fillStyle = alpha(C.violet, 0.3);
        g.fillRect(Math.max(A.x, B.x) * G, Math.max(A.y, B.y) * G, ix * G, iy * G);
      }
      out.innerHTML = "A 的面积 " + A.w * A.h + " 格，B 的面积 " + B.w * B.h + " 格，重叠（紫色）<b>" + inter + "</b> 格；" +
        "合起来一共 " + A.w * A.h + " + " + B.w * B.h + " − " + inter + " = " + ua + " 格。<br>IoU = 重叠 ÷ 合起来 = " + inter + " ÷ " + ua +
        " = <b>" + f(iou, 3) + "</b>。" + (iou > 0.4 ? "超过 0.4：检测时会认为这两个框框的是同一张脸，删掉分数低的那个。" :
          "不到 0.4：检测时会认为是两张不同的脸，两个框都留着。") + " 用鼠标或手指拖动方框试试。";
    }
    function hit(b, x, y) { return x >= b.x * G && x <= (b.x + b.w) * G && y >= b.y * G && y <= (b.y + b.h) * G; }
    pointer(cv, {
      down: function (x, y) {
        drag = hit(B, x, y) ? B : hit(A, x, y) ? A : null;
        if (!drag) return false;
        off = [x - drag.x * G, y - drag.y * G];
      },
      move: function (x, y, d) {
        if (!d || !drag) return;
        drag.x = clamp(Math.round((x - off[0]) / G), 0, cols - drag.w);
        drag.y = clamp(Math.round((y - off[1]) / G), 0, rows - drag.h);
        draw();
      },
      up: function () { drag = null; }
    });
    register(root, draw);
  };

  /* ===================== 第四章: NMS 一步一步 ===================== */
  W.nms = function (root) {
    var N = D.nms, cand = N.cand.slice().sort(function (a, b) { return b[4] - a[4]; });
    function iou(a, b) {   // 与 facevision/detector.py 里的 nms 完全相同 (宽高按像素数 +1)
      var xx1 = Math.max(a[0], b[0]), yy1 = Math.max(a[1], b[1]), xx2 = Math.min(a[2], b[2]), yy2 = Math.min(a[3], b[3]);
      var inter = Math.max(0, xx2 - xx1 + 1) * Math.max(0, yy2 - yy1 + 1);
      return inter / ((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter);
    }
    // 预先把每一步的状态算好: c=候选, low=分数太低被删, dup=重复被删, keep=保留
    var st = cand.map(function () { return "c"; }), steps = [];
    steps.push({ st: st.slice(), cur: -1, t: "检测器其实一下子报了 " + cand.length + " 个框（这里只画出分数 ≥ 0.2 的，蓝色是 ≥ 0.5 的，灰色是 < 0.5 的）。同一张脸被附近好几个“同学”重复框中了。" });
    var low = 0;
    cand.forEach(function (c, i) { if (c[4] < 0.5) { st[i] = "low"; low++; } });
    steps.push({ st: st.slice(), cur: -1, t: "第一步：分数低于 0.5 的 " + low + " 个框不够自信，先删掉。还剩 " + st.filter(function (s) { return s === "c"; }).length + " 个。" });
    var kept = [];
    for (;;) {
      var bi = st.indexOf("c");
      if (bi < 0) break;
      st[bi] = "keep"; kept.push(cand[bi]);
      var ious = [];
      cand.forEach(function (c, i) {
        if (st[i] !== "c") return;
        var v = iou(cand[bi], c);
        if (v > 0.4) { st[i] = "dup"; ious.push(v); }
      });
      steps.push({ st: st.slice(), cur: bi, t: "剩下的框里分数最高的是 " + f(cand[bi][4], 2) + "（紫色），保留它。" + (ious.length ?
        "和它重叠 IoU 超过 0.4 的 " + ious.length + " 个框（红色虚线）被当成重复删掉，它们和紫框的 IoU 分别是 " +
        ious.map(function (v) { return f(v, 2); }).join("、") + "。" : "没有和它重叠超过 0.4 的框。") });
      st = st.map(function (s) { return s === "dup" ? "gone" : s; });
    }
    var ok = kept.length === N.ref.length && kept.every(function (k, i) {
      return N.ref[i].slice(0, 4).every(function (v, j) { return Math.abs(v - k[j]) < 0.6; });
    });
    steps.push({ st: st.slice(), cur: -2, t: "结束：最后剩下 " + kept.length + " 个框，正好是照片里的 " + kept.length + " 张脸（左边那张脸有一半在画面外，也找到了）。" +
      (ok ? "这一页用 JavaScript 重算的结果和项目里真正的检测器完全一致。" : "注意：这里的重算结果和项目检测器有出入。") });
    var k = 0;
    var box = controls(root);
    var lab;
    buttons(box, ["上一步", "下一步", "从头再来"], function (i) { k = i === 2 ? 0 : clamp(k + (i ? 1 : -1), 0, steps.length - 1); draw(); });
    lab = el("span", "", box); lab.style.color = "var(--muted)";
    var cv = el("canvas", "", root); cv.setAttribute("role", "img");
    var out = readout(root);
    var im = loadImg(N.img, function () { draw(); });
    function draw() {
      var C = colors(), s = Math.min(avail(root, 380), 380), sc = s / N.w;
      var g = fit(cv, s, s * N.h / N.w);
      if (im.complete) g.drawImage(im, 0, 0, s, s * N.h / N.w);
      g.save(); g.beginPath(); g.rect(0, 0, s, s * N.h / N.w); g.clip();
      var S = steps[k];
      var order = cand.map(function (_, i) { return i; }).reverse();
      order.forEach(function (i) {
        var b = cand[i], t = S.st[i];
        var x = b[0] * sc, y = b[1] * sc, bw = (b[2] - b[0]) * sc, bh = (b[3] - b[1]) * sc;
        if (t === "c") { g.strokeStyle = b[4] >= 0.5 ? C.s[0] : alpha(C.muted, 0.9); g.lineWidth = 1.5; }
        else if (t === "low") { g.strokeStyle = alpha(C.muted, 0.35); g.lineWidth = 1; }
        else if (t === "gone") { g.strokeStyle = alpha(C.s[7], 0.18); g.lineWidth = 1; }
        else return;
        g.strokeRect(x, y, bw, bh);
      });
      cand.forEach(function (b, i) {
        if (S.st[i] !== "keep") return;
        var x = b[0] * sc, y = b[1] * sc;
        g.strokeStyle = C.violet; g.lineWidth = i === S.cur ? 4 : 3;
        g.strokeRect(x, y, (b[2] - b[0]) * sc, (b[3] - b[1]) * sc);
        var txt = f(b[4], 2);
        g.font = font(12, "700");
        var tw = g.measureText(txt).width + 10, lx = Math.max(2, x);
        g.fillStyle = C.violet; g.fillRect(lx, Math.max(0, y - 18), tw, 18);
        g.fillStyle = C.surface; g.textBaseline = "middle"; g.textAlign = "left";
        g.fillText(txt, lx + 5, Math.max(0, y - 18) + 9.5);
      });
      // 这一步被删掉的重复框和紫框几乎重合, 画在最上层并用虚线, 才看得见
      g.setLineDash([6, 4]); g.strokeStyle = C.s[7]; g.lineWidth = 2;
      cand.forEach(function (b, i) { if (S.st[i] === "dup") g.strokeRect(b[0] * sc, b[1] * sc, (b[2] - b[0]) * sc, (b[3] - b[1]) * sc); });
      g.setLineDash([]);
      if (S.cur === -2) N.ref_kps.forEach(function (kk) { kk.forEach(function (p) { dot(g, p[0] * sc, p[1] * sc, 3.5, C.violet, "#ffffff"); }); });
      g.restore();
      lab.textContent = "第 " + (k + 1) + " / " + steps.length + " 步";
      cv.setAttribute("aria-label", S.t);
      out.textContent = S.t;
    }
    register(root, draw);
  };

  /* ===================== 第五章: 把脸摆正 ===================== */
  W.align = function (root) {
    var P = { rot: 22, sc: 0.8, dx: 18, dy: -10 };
    var im = loadImg(D.aligned, function () { draw(); });
    var box = controls(root);
    slider(box, "al-rot", "歪头", -40, 40, 1, P.rot, function (v) { return v + "°"; }, function (v) { P.rot = v; draw(); });
    slider(box, "al-sc", "远近", 0.55, 1.3, 0.01, P.sc, function (v) { return f(v, 2) + " 倍"; }, function (v) { P.sc = v; draw(); });
    var box2 = controls(root);
    slider(box2, "al-dx", "左右", -40, 40, 1, P.dx, function (v) { return v + ""; }, function (v) { P.dx = v; draw(); });
    slider(box2, "al-dy", "上下", -40, 40, 1, P.dy, function (v) { return v + ""; }, function (v) { P.dy = v; draw(); });
    var row = el("div", "row2 tight", root), p1 = el("div", "", row), p2 = el("div", "", row);
    el("p", "ptitle", p1, "拍到的照片（脸是歪的）");
    var c1 = el("canvas", "", p1); c1.setAttribute("role", "img"); c1.setAttribute("aria-label", "歪着的人脸和 5 个关键点");
    el("p", "ptitle", p2, "摆正后的标准脸");
    var c2 = el("canvas", "", p2); c2.setAttribute("role", "img"); c2.setAttribute("aria-label", "摆正后的人脸");
    var out = readout(root);
    function size(p) { return Math.max(120, Math.min(p.clientWidth || 260, 260)); }
    function draw() {
      var C = colors(), S = size(p1), S2 = size(p2);
      var g = fit(c1, S, S);
      g.fillStyle = C.bg; g.fillRect(0, 0, S, S);
      var k = P.sc * S / 140, a = rad(P.rot), cx = S / 2 + P.dx * S / 260, cy = S / 2 + P.dy * S / 260;   // 平移量按画布大小缩放
      var tf = function (p) {   // 标准脸坐标 -> 照片坐标: 先平移到中心, 旋转, 缩放
        var x = (p[0] - 56) * k, y = (p[1] - 56) * k;
        return [cx + x * Math.cos(a) - y * Math.sin(a), cy + x * Math.sin(a) + y * Math.cos(a)];
      };
      g.save(); g.translate(cx, cy); g.rotate(a); g.scale(k, k);
      if (im.complete) g.drawImage(im, -56, -56, 112, 112);
      g.restore();
      var pts = TEMPLATE.map(tf);
      pts.forEach(function (p, i) { dot(g, p[0], p[1], 3.5, C.s[i], "#ffffff"); });
      g.strokeStyle = C.violet; g.lineWidth = 1.5; g.beginPath(); g.moveTo(pts[0][0], pts[0][1]); g.lineTo(pts[1][0], pts[1][1]); g.stroke();
      // 只用两只眼睛算相似变换: 缩放 = 标准眼距 / 实际眼距, 旋转 = 标准角度 - 实际角度
      var vx = pts[1][0] - pts[0][0], vy = pts[1][1] - pts[0][1];
      var tx = TEMPLATE[1][0] - TEMPLATE[0][0], ty = TEMPLATE[1][1] - TEMPLATE[0][1];
      var Lo = Math.hypot(vx, vy), Lt = Math.hypot(tx, ty);
      var s = Lt / Lo, r = Math.atan2(ty, tx) - Math.atan2(vy, vx);
      var mo = [(pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2];
      var mt = [(TEMPLATE[0][0] + TEMPLATE[1][0]) / 2, (TEMPLATE[0][1] + TEMPLATE[1][1]) / 2];
      var g2 = fit(c2, S2, S2), d = S2 / 112;
      g2.fillStyle = "#000000"; g2.fillRect(0, 0, S2, S2);
      g2.save(); g2.scale(d, d); g2.translate(mt[0], mt[1]); g2.rotate(r); g2.scale(s, s); g2.translate(-mo[0], -mo[1]);
      g2.drawImage(c1, 0, 0, S, S);
      g2.restore();
      TEMPLATE.forEach(function (p) {
        g2.beginPath(); g2.arc(p[0] * d, p[1] * d, 7, 0, 2 * Math.PI); g2.strokeStyle = C.violet; g2.lineWidth = 2; g2.stroke();
      });
      var ang = deg(Math.atan2(vy, vx));
      out.innerHTML = "两只眼睛的连线：长 " + f(Lo, 1) + " 像素，倾斜 " + f(ang, 1) + "°。标准脸里两眼相距 " + f(Lt, 1) + " 像素、几乎是水平的。<br>" +
        "所以要放大 " + f(Lt, 1) + " ÷ " + f(Lo, 1) + " = <b>" + f(s, 3) + "</b> 倍，再旋转 <b>" + f(deg(r), 1) + "°</b>，最后平移，让两眼中点对上标准位置。" +
        "右图里 5 个彩色点都落进了紫圈（标准位置）：脸摆正了。";
    }
    register(root, draw);
  };

  /* ===================== 第六章: 512 个数的"条形码" ===================== */
  W.barcode = function (root) {
    var T = D.trio, F = T.faces, hover = -1;
    var redraw = function () { draw(); };
    var ims = F.map(function (x) { return loadImg(x.img, redraw); });
    var cv = el("canvas", "", root); cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", "三张脸各自的 512 个数，画成 16 行 32 列的色块");
    var tip = tooltip(root);
    var paint = legend(root, [{ c: "neg", t: "负数（越深越小）" }, { c: "mid", t: "接近 0" }, { c: "pos", t: "正数（越深越大）" }]);
    var out = readout(root);
    var geo = null;
    var names = ["照片 A", "照片 B（同一个人）", "照片 C（另一个人）"];
    function layout(w) {
      if (w >= 600) {   // 宽屏: 三张并排, 方便对比同一格
        var gap = 16, gw = Math.floor((w - 2 * gap) / 3), th = 48;
        return { wide: true, h: th + 8 + gw / 2, cells: [0, 1, 2].map(function (i) {
          return { tx: i * (gw + gap), ty: 0, th: th, x: i * (gw + gap), y: th + 8, gw: gw };
        }) };
      }
      var t2 = 44, g2 = w - t2 - 10, rowh = Math.max(t2, g2 / 2) + 30;   // 手机: 一张一行, 名字写在上面
      return { wide: false, h: 3 * rowh, cells: [0, 1, 2].map(function (i) {
        return { tx: 0, ty: i * rowh + 24, th: t2, x: t2 + 10, y: i * rowh + 24, gw: g2 };
      }) };
    }
    function draw() {
      var C = colors(), w = avail(root, 760), L = layout(w);
      var g = fit(cv, w, L.h);
      geo = L;
      F.forEach(function (x, i) {
        var c = L.cells[i];
        if (ims[i].complete) g.drawImage(ims[i], c.tx, c.ty, c.th, c.th);
        g.fillStyle = C.ink; g.font = font(12.5, "600"); g.textAlign = "left";
        if (L.wide) { g.textBaseline = "middle"; g.fillText(names[i], c.tx + c.th + 8, c.ty + c.th / 2); }
        else { g.textBaseline = "bottom"; g.fillText(names[i], 0, c.ty - 5); }
        drawCode(g, x.emb, c.x, c.y, c.gw, C);
        if (hover >= 0) {
          var cell = c.gw / 32;
          g.strokeStyle = C.ink; g.lineWidth = 2;
          g.strokeRect(c.x + (hover % 32) * cell - 1, c.y + Math.floor(hover / 32) * cell - 1, cell + 1, cell + 1);
        }
      });
      paint(C);
      out.innerHTML = "A 和 B（同一个人）：512 对数字一一相乘再加起来 = <b>" + f(T.cos_ab, 4) + "</b> → <span class=\"verdict-yes\">判为同一个人</span>。<br>" +
        "A 和 C（不同的人）：同样算 = <b>" + f(T.cos_ac, 4) + "</b> → <span class=\"verdict-no\">判为不同的人</span>。<br>" +
        "单看某一格几乎看不出规律（把鼠标放到格子上对比一下），要把 512 个数当成一个整体来比。";
    }
    pointer(cv, {
      down: function () { return false; },
      move: function (x, y) {
        var hit = -1;
        if (geo) geo.cells.forEach(function (c) {
          var cell = c.gw / 32;
          if (x >= c.x && x < c.x + c.gw && y >= c.y && y < c.y + c.gw / 2) hit = Math.floor((y - c.y) / cell) * 32 + Math.floor((x - c.x) / cell);
        });
        if (hit !== hover) { hover = hit; draw(); }
        if (hit >= 0) tip.show(cv, x, y, "第 " + (hit + 1) + " 个数：A " + f(F[0].emb[hit], 3) + "，B " + f(F[1].emb[hit], 3) + "，C " + f(F[2].emb[hit], 3));
        else tip.hide();
      },
      leave: function () { hover = -1; tip.hide(); draw(); }
    });
    register(root, draw);
  };

  /* ===================== 第六章: 两个箭头的夹角 ===================== */
  W.vec2d = function (root) {
    var thr = 0.2432, A = 20, B = 70, drag = null;
    var box = controls(root);
    var sa = slider(box, "v-a", "箭头 a 的方向", 0, 359, 1, A, function (v) { return v + "°"; }, function (v) { A = v; draw(); });
    var sb = slider(box, "v-b", "箭头 b 的方向", 0, 359, 1, B, function (v) { return v + "°"; }, function (v) { B = v; draw(); });
    var cv = el("canvas", "drag", root); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "单位圆上的两个箭头和它们的夹角");
    var paint = legend(root, [{ c: 0, t: "箭头 a（照片 1 的特征）", line: true }, { c: 1, t: "箭头 b（照片 2 的特征）", line: true }]);
    var out = readout(root);
    var geo = null;
    function draw() {
      var C = colors(), S = Math.min(avail(root, 340), 340), g = fit(cv, S, S), cx = S / 2, cy = S / 2, R = S * 0.36;
      geo = { cx: cx, cy: cy, R: R };
      var ta = Math.acos(thr);
      g.fillStyle = alpha(C.violet, 0.10);
      g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, R * 1.18, -rad(A) - ta, -rad(A) + ta); g.closePath(); g.fill();
      g.strokeStyle = C.line2; g.lineWidth = 1;
      g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.stroke();
      g.beginPath(); g.moveTo(cx - R * 1.2, cy); g.lineTo(cx + R * 1.2, cy); g.moveTo(cx, cy - R * 1.2); g.lineTo(cx, cy + R * 1.2); g.stroke();
      var pa = [cx + R * Math.cos(rad(A)), cy - R * Math.sin(rad(A))], pb = [cx + R * Math.cos(rad(B)), cy - R * Math.sin(rad(B))];
      var th = ((B - A) % 360 + 360) % 360; if (th > 180) th = 360 - th;
      var start = -rad(A), end = -rad(B);
      var ccw = ((B - A) % 360 + 360) % 360 <= 180;
      g.strokeStyle = C.muted; g.lineWidth = 1.5; g.beginPath(); g.arc(cx, cy, R * 0.32, start, end, ccw); g.stroke();
      arrow(g, cx, cy, pa[0], pa[1], C.s[0], 3);
      arrow(g, cx, cy, pb[0], pb[1], C.s[1], 3);
      g.fillStyle = C.ink; g.font = font(14, "700"); g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText("a", cx + R * 1.1 * Math.cos(rad(A)), cy - R * 1.1 * Math.sin(rad(A)));
      g.fillText("b", cx + R * 1.1 * Math.cos(rad(B)), cy - R * 1.1 * Math.sin(rad(B)));
      g.font = font(11); g.fillStyle = C.muted;
      g.fillText("紫色扇形：和 a 夹角 < 75.9°", cx, S - 10);
      paint(C);
      var ax = Math.cos(rad(A)), ay = Math.sin(rad(A)), bx = Math.cos(rad(B)), by = Math.sin(rad(B)), c = ax * bx + ay * by;
      out.innerHTML = "a = (" + f(ax, 2) + ", " + f(ay, 2) + ")，b = (" + f(bx, 2) + ", " + f(by, 2) + ")，两个箭头长度都是 1。<br>" +
        "a·b = " + f(ax, 2) + "×" + f(bx, 2) + " + " + f(ay, 2) + "×" + f(by, 2) + " = <b>" + f(c, 3) + "</b> = cos " + f(th, 0) + "°。" +
        (c > thr ? "大于 0.243 → <span class=\"verdict-yes\">判为同一个人</span>" : "不大于 0.243 → <span class=\"verdict-no\">判为不同的人</span>") +
        "。拖动箭头的尖端试试。";
    }
    pointer(cv, {
      down: function (x, y) {
        if (!geo) return false;
        var da = Math.hypot(x - (geo.cx + geo.R * Math.cos(rad(A))), y - (geo.cy - geo.R * Math.sin(rad(A))));
        var db = Math.hypot(x - (geo.cx + geo.R * Math.cos(rad(B))), y - (geo.cy - geo.R * Math.sin(rad(B))));
        if (Math.min(da, db) > 28) return false;
        drag = db < da ? "b" : "a";
      },
      move: function (x, y, d) {
        if (!d || !drag) return;
        var ang = Math.round((deg(Math.atan2(geo.cy - y, x - geo.cx)) + 360) % 360);
        if (drag === "a") { A = ang; sa.set(A); } else { B = ang; sb.set(B); }
        draw();
      },
      up: function () { drag = null; }
    });
    register(root, draw);
  };

  /* ===================== 第七章: 加了间隔的打分曲线 ===================== */
  W.margin = function (root) {
    var m = 0.5, th = 36.87;
    var box = controls(root);
    slider(box, "mg-m", "难度（间隔 m）", 0, 0.8, 0.05, m, function (v) { return f(v, 2) + " ≈ " + f(deg(v), 0) + "°"; }, function (v) { m = v; draw(); });
    slider(box, "mg-t", "夹角 θ", 0, 120, 0.5, th, function (v) { return f(v, 1) + "°"; }, function (v) { th = v; draw(); });
    var cv = el("canvas", "", root); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "两条打分曲线：普通 cos θ 和 ArcFace 的 cos(θ+m)");
    var paint = legend(root, [{ c: 0, t: "普通打分 cos θ", line: true }, { c: 1, t: "ArcFace 打分 cos(θ + m)", line: true }]);
    var out = readout(root);
    function draw() {
      var C = colors(), w = avail(root, 680), h = 284;
      var g = fit(cv, w, h), F = frame(w, h, { l: 40, r: 14, t: 14, b: 44 }, [0, 120], [-0.6, 1.05]);
      axes(g, F, C, [0, 20, 40, 60, 80, 100, 120], [-0.5, 0, 0.5, 1], function (v) { return v + "°"; }, function (v) { return f(v, 1); },
        "夹角 θ（特征和本人中心方向差多少度）", "正确答案的得分");
      [[function (t) { return Math.cos(rad(t)); }, C.s[0]], [function (t) { return Math.cos(rad(t) + m); }, C.s[1]]].forEach(function (s) {
        g.strokeStyle = s[1]; g.lineWidth = 2; g.beginPath();
        for (var t = 0; t <= 120.001; t += 1) { if (t) g.lineTo(F.x(t), F.y(s[0](t))); else g.moveTo(F.x(t), F.y(s[0](t))); }
        g.stroke();
      });
      var a = Math.cos(rad(th)), b = Math.cos(rad(th) + m), need = th - deg(m);
      g.strokeStyle = C.muted; g.lineWidth = 1; g.beginPath(); g.moveTo(F.x(th), F.m.t); g.lineTo(F.x(th), h - F.m.b); g.stroke();
      if (need > 0) {   // 想在 ArcFace 下拿到同样的分数, 夹角要缩小到 θ - m
        g.strokeStyle = C.violet; g.lineWidth = 1.5;
        arrow(g, F.x(th) - 4, F.y(a), F.x(need) + 6, F.y(a), C.violet, 1.5);
        dot(g, F.x(need), F.y(a), 4, C.violet, C.surface);
      }
      dot(g, F.x(th), F.y(a), 5, C.s[0], C.surface);
      dot(g, F.x(th), F.y(b), 5, C.s[1], C.surface);
      g.font = font(12, "600"); g.fillStyle = C.ink; g.textAlign = "left"; g.textBaseline = "middle";
      g.fillText(f(a, 2), F.x(th) + 9, F.y(a) - 9);
      g.fillText(f(b, 2), F.x(th) + 9, F.y(b) + 9);
      paint(C);
      out.innerHTML = "夹角 θ = " + f(th, 1) + "°：普通打分 cos θ = <b>" + f(a, 3) + "</b>，ArcFace 打分 cos(θ + m) = <b>" + f(b, 3) + "</b>。<br>" +
        (need > 0 ? "想在 ArcFace 下也拿到 " + f(a, 2) + " 分，夹角必须缩小到 θ − m = <b>" + f(need, 1) + "°</b>（紫色箭头）。这就是“逼着同一个人的照片挤得更紧”。"
          : "夹角已经小于 m，ArcFace 下拿不到这么高的分了：间隔越大，要求越严格。");
    }
    register(root, draw);
  };

  /* ===================== 第七章: 圆环小实验 (真实训练结果) ===================== */
  W.ring = function (root) {
    var T = D.toy, showTest = false, hover = null;
    var box = controls(root);
    var tb = buttons(box, ["只看训练用的照片", "加上没见过的照片（内圈）"], function (i) { showTest = i === 1; draw(); }, 0);
    var row = el("div", "row2", root);
    var panels = [["softmax", "没有间隔（普通 Softmax）"], ["arcface", "ArcFace（间隔 m = 0.5）"]].map(function (p) {
      var d = el("div", "", row);
      el("p", "ptitle", d, p[1]);
      var cv = el("canvas", "", d); cv.setAttribute("role", "img");
      cv.setAttribute("aria-label", p[1] + "：8 个人的照片在圆上的分布");
      var r = el("div", "readout", d);
      return { key: p[0], cv: cv, r: r, pts: [] };
    });
    var leg = [];
    for (var i = 0; i < 8; i++) leg.push({ c: i, t: "第 " + (i + 1) + " 个人" });
    var paint = legend(root, leg);
    var tip = tooltip(root);
    function draw() {
      var C = colors();
      panels.forEach(function (P) {
        var S = Math.max(220, Math.min(P.cv.parentNode.clientWidth || 300, 320)), g = fit(P.cv, S, S), cx = S / 2, cy = S / 2, R = S * 0.37;
        var M = T[P.key];
        g.strokeStyle = C.line2; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.stroke();
        P.pts = [];
        T.label.forEach(function (lab, i) {
          var test = T.is_test[i] === 1;
          if (test && !showTest) return;
          var a = rad(M.angle_deg[i]), r = R * (test ? 0.62 + 0.12 * hash01(i) : 0.86 + 0.12 * hash01(i));
          var x = cx + r * Math.cos(a), y = cy - r * Math.sin(a);
          P.pts.push([x, y, lab, test, M.angle_deg[i]]);
          dot(g, x, y, 3.2, C.s[T.slot[lab]], C.surface);
        });
        g.font = font(12, "700"); g.fillStyle = C.ink; g.textAlign = "center"; g.textBaseline = "middle";
        M.mean_dir_deg.forEach(function (a, lab) {
          g.fillText(String(T.slot[lab] + 1), cx + R * 1.2 * Math.cos(rad(a)), cy - R * 1.2 * Math.sin(rad(a)));
        });
        P.r.innerHTML = "训练照片离本人中心平均 <b>" + f(M.intra_train_mean_deg, 2) + "°</b><br>" +
          "最挤的两个人之间还空着 <b>" + f(M.min_gap_deg, 1) + "°</b><br>" +
          "没见过的照片：平均偏 " + f(M.intra_test_mean_deg, 1) + "°，认对 " + f(M.test_acc * 100, 1) + "%";
      });
      paint(C);
    }
    panels.forEach(function (P) {
      pointer(P.cv, {
        down: function () { return false; },
        move: function (x, y) {
          var best = null, bd = 12;
          P.pts.forEach(function (p) { var d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = p; } });
          if (best) tip.show(P.cv, best[0], best[1], "第 " + (T.slot[best[2]] + 1) + " 个人 · " + (best[3] ? "没见过的照片" : "训练照片") + " · 方向 " + f(best[4], 1) + "°");
          else tip.hide();
        },
        leave: function () { tip.hide(); }
      });
    });
    press(tb, 0);
    register(root, draw);
  };

  /* ===================== 第八章: 训练曲线 ===================== */
  W.train = function (root) {
    var Y = D.train.lfw, hover = -1;
    var cv = el("canvas", "", root); cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", "自训练模型每一轮在 LFW 上的正确率：从 " + f(Y[0], 2) + "% 升到 " + f(Y[Y.length - 1], 2) + "%");
    var tip = tooltip(root);
    var F = null;
    function draw() {
      var C = colors(), w = avail(root, 680), h = 260;
      var g = fit(cv, w, h);
      F = frame(w, h, { l: 44, r: 112, t: 14, b: 30 }, [0.6, 10.4], [86, 100.5]);
      axes(g, F, C, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [86, 88, 90, 92, 94, 96, 98, 100], function (v) { return "第" + v + "轮"; }, function (v) { return v + "%"; },
        "", "LFW 正确率");
      [[98.5, "PDF 目标 98.5%"], [99.85, "老师 R50 99.85%"]].forEach(function (r) {
        var y = Math.round(F.y(r[0])) + 0.5;
        g.strokeStyle = C.muted; g.lineWidth = 1; g.beginPath(); g.moveTo(F.m.l, y); g.lineTo(w - F.m.r, y); g.stroke();
        g.fillStyle = C.muted; g.font = font(11); g.textAlign = "left"; g.textBaseline = "middle";
        g.fillText(r[1], w - F.m.r + 6, y);
      });
      g.strokeStyle = C.s[0]; g.lineWidth = 2; g.beginPath();
      Y.forEach(function (v, i) { if (i) g.lineTo(F.x(i + 1), F.y(v)); else g.moveTo(F.x(i + 1), F.y(v)); });
      g.stroke();
      Y.forEach(function (v, i) { dot(g, F.x(i + 1), F.y(v), i === hover ? 6 : 4, C.s[0], C.surface); });
      g.font = font(12, "600"); g.fillStyle = C.ink; g.textAlign = "left"; g.textBaseline = "middle";
      g.fillText(f(Y[Y.length - 1], 2) + "%", F.x(Y.length) + 9, F.y(Y[Y.length - 1]) + 12);
      g.fillText(f(Y[0], 2) + "%", F.x(1) + 9, F.y(Y[0]));
    }
    pointer(cv, {
      down: function () { return false; },
      move: function (x) {
        if (!F) return;
        var i = clamp(Math.round(F.ix(x)) - 1, 0, Y.length - 1);
        if (i !== hover) { hover = i; draw(); }
        tip.show(cv, F.x(i + 1), F.y(Y[i]), "第 " + (i + 1) + " 轮：" + f(Y[i], 3) + "%");
      },
      leave: function () { hover = -1; tip.hide(); draw(); }
    });
    register(root, draw);
  };

  /* ===================== 第九章: 自己来选阈值 (6000 对真实数据) ===================== */
  W.thresh = function (root) {
    var same = D.lfw.same.map(function (v) { return v / 1000; }), diff = D.lfw.diff.map(function (v) { return v / 1000; });
    var t = 0.243, zoom = false, lo = -0.15, hi = 1.0, bw = 0.025, nb = Math.round((hi - lo) / bw);
    function hist(a) { var h = new Array(nb).fill(0); a.forEach(function (v) { h[clamp(Math.floor((v - lo) / bw), 0, nb - 1)]++; }); return h; }
    var hs = hist(same), hd = hist(diff), ymaxAll = Math.max.apply(null, hs.concat(hd));
    var box = controls(root);
    var sl = slider(box, "th-t", "阈值 t", -0.15, 1.0, 0.001, t, function (v) { return f(v, 3); }, function (v) { t = v; press(pb, -1); draw(); });
    var pb = buttons(box, ["10 折选出的 0.243", "很严格 0.40", "很宽松 0.05"], function (i) { t = [0.243, 0.4, 0.05][i]; sl.set(t); draw(); }, 0);
    var box2 = controls(root);
    var zb = buttons(box2, ["正常比例", "放大底部（看清少数几对）"], function (i) { zoom = i === 1; draw(); }, 0);
    var cv = el("canvas", "hdrag", root); cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", "6000 对照片的相似度分布：同一个人的照片对大多在 0.4 以上，不同人的大多在 0 附近");
    var paint = legend(root, [{ c: 0, t: "同一个人的照片对（3000 对）" }, { c: 1, t: "不同人的照片对（3000 对）" }]);
    var out = readout(root);
    var F = null;
    function draw() {
      var C = colors(), w = avail(root, 720), h = 304, ymax = zoom ? 30 : Math.ceil(ymaxAll / 100) * 100;
      var g = fit(cv, w, h);
      F = frame(w, h, { l: 44, r: 12, t: 24, b: 44 }, [lo, hi], [0, ymax]);
      var yt = zoom ? [0, 10, 20, 30] : [0, Math.round(ymax / 4), Math.round(ymax / 2), Math.round(ymax * 3 / 4), ymax];
      axes(g, F, C, [-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1.0], yt, function (v) { return f(v, 1); }, String, "相似度（cos）", "照片对的数量");
      g.save(); g.beginPath(); g.rect(F.m.l, F.m.t - 1, w - F.m.l - F.m.r, h - F.m.t - F.m.b + 1); g.clip();
      [[hd, C.s[1], function (x) { return x > t; }], [hs, C.s[0], function (x) { return x <= t; }]].forEach(function (s) {
        var hh = s[0];
        for (var i = 0; i < nb; i++) {   // 判错的那一侧加深颜色
          if (!hh[i]) continue;
          var x0 = lo + i * bw, wrong = s[2](x0 + bw / 2);
          g.fillStyle = alpha(s[1], wrong ? 0.55 : 0.14);
          g.fillRect(F.x(x0) + 1, F.y(hh[i]), F.x(x0 + bw) - F.x(x0) - 2, F.y(0) - F.y(hh[i]));
        }
        g.strokeStyle = s[1]; g.lineWidth = 2; g.beginPath();
        g.moveTo(F.x(lo), F.y(0));
        for (var j = 0; j < nb; j++) { g.lineTo(F.x(lo + j * bw), F.y(hh[j])); g.lineTo(F.x(lo + (j + 1) * bw), F.y(hh[j])); }
        g.lineTo(F.x(hi), F.y(0)); g.stroke();
      });
      g.restore();
      var tx = F.x(t);
      g.strokeStyle = C.violet; g.lineWidth = 2; g.beginPath(); g.moveTo(tx, F.m.t); g.lineTo(tx, h - F.m.b); g.stroke();
      dot(g, tx, F.m.t + 6, 6, C.violet, C.surface);
      paint(C);
      var rej = same.filter(function (v) { return v <= t; }).length, acc = diff.filter(function (v) { return v > t; }).length;
      var right = 6000 - rej - acc;
      out.innerHTML = "阈值 t = <b>" + f(t, 3) + "</b>（相当于两个特征的夹角 " + f(deg(Math.acos(clamp(t, -1, 1))), 1) + "°）：" +
        "相似度大于 t 判为同一个人。<br>同一个人却被拒绝：<b>" + rej + "</b> / 3000 对　｜　不同的人却被放行：<b>" + acc + "</b> / 3000 对<br>" +
        "6000 对里答对 " + right + " 对，正确率 <b>" + f(right / 60, 2) + "%</b>。拖动紫线，或者用上面的滑杆试试。";
    }
    pointer(cv, {
      down: function (x) { if (!F) return false; t = clamp(F.ix(x), lo, hi); sl.set(t); press(pb, -1); draw(); },
      move: function (x, y, d) { if (!d) return; t = clamp(F.ix(x), lo, hi); sl.set(t); draw(); }
    });
    press(zb, 0);
    register(root, draw);
  };

  /* ===================== 第十章: 量化 = 用更少的刻度 ===================== */
  W.quant = function (root) {
    var img = D.face64, bits = 3;
    var box = controls(root);
    slider(box, "q-bits", "每个数用几位", 1, 8, 1, bits, function (v) { return v + " 位"; }, function (v) { bits = v; draw(); });
    var row = el("div", "row2 tight", root), p1 = el("div", "", row), p2 = el("div", "", row);
    el("p", "ptitle", p1, "原图：256 种亮度");
    var c1 = el("canvas", "", p1); c1.setAttribute("role", "img"); c1.setAttribute("aria-label", "原始灰度人脸");
    var t2 = el("p", "ptitle", p2, "");
    var c2 = el("canvas", "", p2); c2.setAttribute("role", "img");
    var out = readout(root);
    function paint(cv, S, val) {
      var g = fit(cv, S, S), c = S / 64;
      for (var i = 0; i < 64 * 64; i++) {
        var v = val(img[i]); g.fillStyle = "rgb(" + v + "," + v + "," + v + ")";
        g.fillRect((i % 64) * c, Math.floor(i / 64) * c, c + 0.5, c + 0.5);
      }
    }
    function draw() {
      var S = Math.max(120, Math.min(p1.clientWidth || 260, 260)), L = Math.pow(2, bits), err = 0;
      var q = function (v) { return Math.round(Math.round(v / 255 * (L - 1)) * 255 / (L - 1)); };
      paint(c1, S, function (v) { return v; });
      paint(c2, S, q);
      img.forEach(function (v) { err += Math.abs(q(v) - v); });
      t2.textContent = "量化后：" + L + " 种亮度";
      c2.setAttribute("aria-label", "量化到 " + L + " 种亮度后的人脸");
      out.innerHTML = bits + " 位只能表示 2<sup>" + bits + "</sup> = <b>" + L + "</b> 种亮度，每个数都被“四舍五入”到最近的那一档。" +
        "平均每个像素差了 <b>" + f(err / img.length, 1) + "</b> 个亮度级，存储只要原来的 " + bits + "/8。" +
        (bits >= 6 ? "几乎看不出区别。" : bits >= 4 ? "仔细看才能发现脸上的明暗出现了“台阶”。" : "台阶很明显了，但还认得出是谁。");
    }
    register(root, draw);
  };

  /* ===================== 第十一章: 贴纸跟着脸走 ===================== */
  W.sticker = function (root) {
    var P = { rot: -15, sc: 1, dx: 0 };
    var box = controls(root);
    slider(box, "st-rot", "歪头", -35, 35, 1, P.rot, function (v) { return v + "°"; }, function (v) { P.rot = v; draw(); });
    slider(box, "st-sc", "远近", 0.6, 1.3, 0.01, P.sc, function (v) { return f(v, 2) + " 倍"; }, function (v) { P.sc = v; draw(); });
    slider(box, "st-dx", "左右", -50, 50, 1, P.dx, function (v) { return v + ""; }, function (v) { P.dx = v; draw(); });
    var cv = el("canvas", "", root); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "一张卡通脸戴着墨镜，墨镜跟着脸转动和缩放");
    var out = readout(root);
    function draw() {
      var C = colors(), S = Math.min(avail(root, 320), 320), g = fit(cv, S, S);
      var k = P.sc * S / 240, a = rad(P.rot), cx = S / 2 + P.dx * S / 320, cy = S / 2;
      var tf = function (p) { var x = (p[0] - 100) * k, y = (p[1] - 105) * k; return [cx + x * Math.cos(a) - y * Math.sin(a), cy + x * Math.sin(a) + y * Math.cos(a)]; };
      g.save(); g.translate(cx, cy); g.rotate(a); g.scale(k, k); g.translate(-100, -105);
      g.fillStyle = C.bg; g.strokeStyle = C.line2; g.lineWidth = 3 / k;
      g.beginPath(); g.ellipse(100, 105, 78, 92, 0, 0, 2 * Math.PI); g.fill(); g.stroke();
      g.fillStyle = C.ink;
      g.beginPath(); g.arc(70, 92, 6, 0, 2 * Math.PI); g.fill();
      g.beginPath(); g.arc(130, 92, 6, 0, 2 * Math.PI); g.fill();
      g.strokeStyle = C.ink; g.lineWidth = 3 / k;
      g.beginPath(); g.moveTo(100, 105); g.lineTo(95, 128); g.lineTo(104, 128); g.stroke();
      g.beginPath(); g.arc(100, 140, 24, 0.15 * Math.PI, 0.85 * Math.PI); g.stroke();
      g.restore();
      // 眼睛在画面里的位置 -> 两点相似变换 -> 把墨镜贴上去
      var eL = tf([70, 92]), eR = tf([130, 92]);
      var vx = eR[0] - eL[0], vy = eR[1] - eL[1], d = Math.hypot(vx, vy), s = d / 90, r = Math.atan2(vy, vx);
      g.save(); g.translate((eL[0] + eR[0]) / 2, (eL[1] + eR[1]) / 2); g.rotate(r); g.scale(s, s); g.translate(-100, -40);
      g.fillStyle = alpha(C.ink, 0.86); g.strokeStyle = C.ink; g.lineWidth = 3;
      [55, 145].forEach(function (x) {
        g.beginPath();
        if (g.roundRect) g.roundRect(x - 34, 20, 68, 42, 14); else g.rect(x - 34, 20, 68, 42);
        g.fill(); g.stroke();
      });
      g.beginPath(); g.moveTo(89, 34); g.quadraticCurveTo(100, 26, 111, 34); g.stroke();
      g.beginPath(); g.moveTo(21, 30); g.lineTo(-8, 22); g.moveTo(179, 30); g.lineTo(208, 22); g.stroke();
      g.strokeStyle = alpha(C.surface, 0.7); g.lineWidth = 3;
      g.beginPath(); g.moveTo(36, 30); g.lineTo(48, 26); g.moveTo(126, 30); g.lineTo(138, 26); g.stroke();
      g.restore();
      out.innerHTML = "眼睛在画面里相距 " + f(d, 1) + " 像素，贴纸上两个镜片中心相距 90 像素 → 贴纸缩放 <b>" + f(s, 3) + "</b> 倍；" +
        "两眼连线倾斜 " + f(deg(r), 1) + "° → 贴纸也转 <b>" + f(deg(r), 1) + "°</b>；最后把镜片中点移到两眼中点。" +
        "和第五章“摆正”用的是同一套数学，只是方向反过来。";
    }
    register(root, draw);
  };

  /* ===================== 第十一章: 磨皮 = 保边的平滑 (一维演示) ===================== */
  W.guided = function (root) {
    var N = 160, r = 6, sig = 18;
    var seed = 7;
    function rnd() { seed |= 0; seed = seed + 0x6D2B79F5 | 0; var t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }
    var raw = [];
    for (var i = 0; i < N; i++) {
      var base = i < 80 ? 178 : 72;
      if (i >= 28 && i <= 33) base -= 26;   // 一个小痘印
      raw.push(base + (rnd() - 0.5) * 26);
    }
    function boxf(a, rr) {
      return a.map(function (_, i) {
        var s = 0, n = 0;
        for (var j = i - rr; j <= i + rr; j++) { s += a[clamp(j, 0, N - 1)]; n++; }
        return s / n;
      });
    }
    function guided(p, rr, eps) {   // 自引导的导向滤波: a = var/(var+eps), b = (1-a)·mean, 输出 = mean(a)·p + mean(b)
      var m = boxf(p, rr), m2 = boxf(p.map(function (v) { return v * v; }), rr);
      var A = m.map(function (mv, i) { var v = m2[i] - mv * mv; return v / (v + eps); });
      var B = m.map(function (mv, i) { return (1 - A[i]) * mv; });
      var ma = boxf(A, rr), mb = boxf(B, rr);
      return p.map(function (v, i) { return ma[i] * v + mb[i]; });
    }
    var box = controls(root);
    slider(box, "gf-r", "窗口半径", 1, 12, 1, r, function (v) { return v + " 格"; }, function (v) { r = v; draw(); });
    slider(box, "gf-s", "多大的起伏算瑕疵", 2, 60, 1, sig, function (v) { return v + " 级"; }, function (v) { sig = v; draw(); });
    var cv = el("canvas", "", root); cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", "一条亮度曲线：左边是皮肤，右边是眉毛，中间有一个台阶");
    var paint = legend(root, [{ c: "muted", t: "原始亮度（有噪点和一个痘印）", line: true }, { c: 1, t: "普通模糊（取平均）", line: true }, { c: 0, t: "磨皮（导向滤波）", line: true }]);
    var out = readout(root);
    function std(a, i0, i1) { var s = a.slice(i0, i1), m = s.reduce(function (x, y) { return x + y; }, 0) / s.length; return Math.sqrt(s.reduce(function (x, y) { return x + (y - m) * (y - m); }, 0) / s.length); }
    function edgeWidth(a) {   // 从 90% 掉到 10% 用了几格
      var hiV = 72 + 0.9 * 106, loV = 72 + 0.1 * 106, i1 = 79, i2 = 80;
      while (i1 > 40 && a[i1] < hiV) i1--;
      while (i2 < 120 && a[i2] > loV) i2++;
      return i2 - i1 - 1;
    }
    function draw() {
      var C = colors(), w = avail(root, 680), h = 274, bl = boxf(raw, r), gf = guided(raw, r, sig * sig);
      var g = fit(cv, w, h), F = frame(w, h, { l: 40, r: 12, t: 22, b: 44 }, [0, N - 1], [30, 215]);
      axes(g, F, C, [0, 40, 80, 120, 159], [50, 100, 150, 200], function (v) { return String(v); }, String, "位置（一行像素，从左到右）", "亮度");
      g.font = font(11); g.fillStyle = C.muted; g.textAlign = "center"; g.textBaseline = "top";
      g.fillText("皮肤", F.x(50), 4); g.fillText("眉毛", F.x(120), 4); g.fillText("痘印", F.x(30.5), F.y(140));
      [[raw, C.muted, 1.5], [bl, C.s[1], 2], [gf, C.s[0], 2.5]].forEach(function (s) {
        g.strokeStyle = s[1]; g.lineWidth = s[2]; g.beginPath();
        s[0].forEach(function (v, i) { if (i) g.lineTo(F.x(i), F.y(v)); else g.moveTo(F.x(i), F.y(v)); });
        g.stroke();
      });
      paint(C);
      out.innerHTML = "皮肤平坦处的起伏（标准差）：原始 " + f(std(raw, 40, 76), 1) + " → 普通模糊 " + f(std(bl, 40, 76), 1) + " → 磨皮 <b>" + f(std(gf, 40, 76), 1) + "</b><br>" +
        "皮肤到眉毛的台阶宽度：普通模糊 " + edgeWidth(bl) + " 格，磨皮 <b>" + edgeWidth(gf) + "</b> 格（越窄越清晰）。<br>" +
        "普通模糊把台阶也抹成了斜坡（眉毛糊了）；磨皮只抹平比“瑕疵阈值”小的起伏，台阶几乎不动。把阈值拉到 60 看看会发生什么。";
    }
    register(root, draw);
  };

  /* ===================== 第十二章: 3D 捏脸 (真实的 3DMM 数据) ===================== */
  W.face3d = function (root) {
    var B = D.bfm, coef = [0, 0, 0, 0, 0];
    var names = ["形状 1（脸整体变大、下巴变宽）", "形状 2（眼距和嘴变窄）", "形状 3（眉毛抬高、下巴收窄）", "表情 1（张嘴）", "表情 2（咧嘴笑）"];
    var sl = [];
    var box = controls(root);
    names.forEach(function (n, i) {
      sl.push(slider(i < 3 ? box : box2(), "f3-" + i, n, -3, 3, 0.1, 0, function (v) { return (v > 0 ? "+" : "") + f(v, 1) + "σ"; },
        function (v) { coef[i] = v; draw(); }));
    });
    var b2;
    function box2() { if (!b2) b2 = controls(root); return b2; }
    var bb = controls(root);
    buttons(bb, ["随机一张脸", "回到平均脸"], function (i) {
      coef = coef.map(function () { return i ? 0 : Math.round((Math.random() * 2 - 1) * 2 * 10) / 10; });
      coef.forEach(function (v, j) { sl[j].set(v); });
      draw();
    });
    var row = el("div", "row2 tight", root), p1 = el("div", "", row), p2 = el("div", "", row);
    el("p", "ptitle", p1, "正面（68 个点）");
    var c1 = el("canvas", "", p1); c1.setAttribute("role", "img"); c1.setAttribute("aria-label", "3D 人脸模型的 68 个关键点，正面");
    el("p", "ptitle", p2, "侧面（鼻子朝右）");
    var c2 = el("canvas", "", p2); c2.setAttribute("role", "img"); c2.setAttribute("aria-label", "3D 人脸模型的 68 个关键点，侧面");
    var out = readout(root);
    var groups = [[0, 16, 0], [17, 21, 0], [22, 26, 0], [27, 30, 0], [31, 35, 0], [36, 41, 1], [42, 47, 1], [48, 59, 1], [60, 67, 1]];
    function shape() {
      var S = [[], [], []];
      for (var a = 0; a < 3; a++) for (var j = 0; j < 68; j++) {
        var v = B.mean[a][j];
        for (var i = 0; i < 3; i++) v += coef[i] * B.shape[i][a][j];
        for (var e = 0; e < 2; e++) v += coef[3 + e] * B.exp[e][a][j];
        S[a].push(v);
      }
      return S;
    }
    function render(cv, P, side, C) {
      var S = Math.max(120, Math.min(cv.parentNode.clientWidth || 280, 300)), g = fit(cv, S, S), k = S * 0.72 / 150000;
      var proj = function (M, j) {
        return side ? [S / 2 + k * (M[2][j] - 70000), S / 2 - k * (M[1][j] + 18000)] : [S / 2 + k * M[0][j], S / 2 - k * (M[1][j] + 18000)];
      };
      [[B.mean, C.line2, 1], [P, C.ink, 1.8]].forEach(function (L) {
        g.strokeStyle = L[1]; g.lineWidth = L[2];
        groups.forEach(function (gr) {
          g.beginPath();
          for (var j = gr[0]; j <= gr[1]; j++) { var p = proj(L[0], j); if (j === gr[0]) g.moveTo(p[0], p[1]); else g.lineTo(p[0], p[1]); }
          if (gr[2]) g.closePath();
          g.stroke();
        });
      });
      for (var j = 0; j < 68; j++) { var p = proj(P, j); dot(g, p[0], p[1], 2.2, C.violet, C.surface); }
    }
    function draw() {
      var C = colors(), P = shape();
      render(c1, P, false, C);
      render(c2, P, true, C);
      out.innerHTML = "这张脸 = 平均脸 + " + coef.map(function (v, i) { return f(v, 1) + " × " + ["形状 1", "形状 2", "形状 3", "表情 1", "表情 2"][i]; }).join(" + ") +
        "。<br>灰色细线是平均脸。σ 是“标准差”：真人的系数大多在 ±2σ 之内，±3σ 已经是很少见的长相了。";
    }
    register(root, draw);
  };

  /* ===================== 启动: 画出所有图, 宽度变化/切换深浅色时重画 ===================== */
  document.querySelectorAll(".viz[data-widget]").forEach(function (root) {
    var fn = W[root.dataset.widget];
    if (!fn) return;
    try { fn(root); } catch (err) {
      console.error(err);
      root.textContent = "（这个交互图没能加载：" + err.message + "）";
    }
  });
  var raf = 0;
  function redrawAll() {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(function () { live.forEach(function (w) { try { w.draw(); } catch (e) { console.error(e); } }); });
  }
  if (window.ResizeObserver) {
    var lastW = new WeakMap();
    var ro = new ResizeObserver(function (es) {
      var ch = false;
      es.forEach(function (e) { var w = Math.round(e.contentRect.width); if (lastW.get(e.target) !== w) { lastW.set(e.target, w); ch = true; } });
      if (ch) redrawAll();
    });
    live.forEach(function (w) { ro.observe(w.root); });
  } else window.addEventListener("resize", redrawAll);
  if (window.matchMedia) {
    var mq = matchMedia("(prefers-color-scheme: dark)");
    if (mq.addEventListener) mq.addEventListener("change", redrawAll);
  }
  new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
})();
