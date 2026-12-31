// ================= formal view (#paper=1): scene, instruments and map =================
// A separate renderer for the paper layout; the normal views of the page are not touched. World frame: x, y in metres on the track, z up.
const HAZE = [214, 224, 235], YC = 0.35, TXT = '"Segoe UI", system-ui, Arial, sans-serif';
const PAL = {driver: {B: [138, 141, 148], Bd: [108, 111, 118], A: [244, 244, 244], H: [250, 250, 250]}, keep: {B: [226, 116, 48], Bd: [190, 90, 28], A: [252, 238, 224], H: [252, 240, 230]}};
const sp = c => [cv.width / 2 + FPX * c[0] / c[2], cv.height * YC - FPX * c[1] / c[2]];
const rgbs = a => "rgb(" + a.map(v => Math.max(0, Math.min(255, Math.round(v)))).join(",") + ")";
const hz = n => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
function pPath(cs){ ctx.beginPath(); cs.forEach((c, i) => { const [X, Y] = sp(c); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }); ctx.closePath(); }
function fog(rgb, d){ return mix(rgb, HAZE, Math.min(1, Math.pow(d / 640, 1.1))); }
function wq(P, rgb, alpha){ const cs = clipPoly(P.map(p => toCam(p[0], p[1], p[2]))); if (cs.length < 3) return; const d = cs.reduce((a, c) => a + c[2], 0) / cs.length;
  pPath(cs); ctx.fillStyle = rgbs(fog(rgb, d)); if (alpha !== undefined) ctx.globalAlpha = alpha; ctx.fill(); ctx.lineWidth = 0.8; ctx.strokeStyle = ctx.fillStyle; ctx.stroke(); ctx.globalAlpha = 1; }
let TN = null;
function trackN(){ if (TN) return TN; const n = T.s.length; TN = new Float64Array(2 * n); for (let i = 0; i < n; i++){ const dx = T.xl[i] - T.xr[i], dy = T.yl[i] - T.yr[i], m = Math.hypot(dx, dy) || 1; TN[2 * i] = dx / m; TN[2 * i + 1] = dy / m; } return TN; }
const sIdx = s => Math.max(0, Math.min(T.s.length - 1, Math.round(s / 1.554)));
function brakeOnset(lap, a, b){ for (let i = idx(lap, a); i < lap.p.length && lap.p[i] <= b; i++) if (lap.b[i] > 0.05) return lap.p[i]; return null; }

// ---- the car: boxes, tapered prisms and 14-sided wheels in the car's frame (u forward, w left, z up), metres
function wheelP(uc, wc, r, hw, side, mark){ const n = 14, out = [], ring = (w, rr) => Array.from({length: n}, (_, i) => [uc + rr * Math.cos(2 * Math.PI * (i + 0.5) / n), w, r + rr * Math.sin(2 * Math.PI * (i + 0.5) / n)]);
  const wi = wc - side * hw, wo = wc + side * hw, a = ring(wi, r), b = ring(wo, r);
  for (let i = 0; i < n; i++){ const j = (i + 1) % n; out.push([[a[i], a[j], b[j], b[i]], RUBBER]); }
  out.push([a, RUBBER]); out.push([b, [34, 34, 38]]);
  out.push([ring(wo + side * 0.004, r * 0.62), RIM, 0.08]); out.push([ring(wo + side * 0.008, r * 0.2), [40, 40, 44], 0.1]);
  const m1 = ring(wo + side * 0.003, r * 0.93), m2 = ring(wo + side * 0.003, r * 0.84); for (let i = 0; i < n; i += 2){ const j = (i + 1) % n; out.push([[m1[i], m1[j], m2[j], m2[i]], mark, 0.08]); }
  return out; }
const CARP = {};
function carModelPro(k){ if (CARP[k]) return CARP[k]; const P = PAL[k], B = P.B, Bd = P.Bd, A = P.A, HEL = P.H, DK = [22, 23, 27], SIL = [150, 152, 158], RED = [204, 34, 34];
  const mir = (u0, u1, w0, w1, z0, z1, c) => boxQ(u0, u1, w0, w1, z0, z1, c).concat(boxQ(u0, u1, -w1, -w0, z0, z1, c));
  const parts = [].concat(
    boxQ(-2.28, 2.05, -0.80, 0.80, 0.04, 0.09, CARBON),                                              // floor
    prismQ(-2.05, 0.62, 0.09, 0.13, -2.58, 0.48, 0.30, 0.34, CARBON),                               // diffuser
    prismQ(1.05, 0.30, 0.22, 0.58, 2.98, 0.075, 0.16, 0.27, B),                                     // nose
    prismQ(-0.30, 0.44, 0.12, 0.72, 1.10, 0.31, 0.18, 0.60, B),                                     // monocoque
    prismQ(-2.05, 0.17, 0.24, 0.52, -0.25, 0.43, 0.12, 0.98, B),                                    // engine cover
    prismQ(-2.00, 0.02, 0.45, 0.60, -0.95, 0.02, 0.45, 0.98, Bd),                                   // shark fin
    prismQ(1.05, 0.045, 0.584, 0.592, 2.90, 0.045, 0.285, 0.293, A), prismQ(-0.28, 0.045, 0.722, 0.730, 1.05, 0.045, 0.604, 0.612, A), prismQ(-2.04, 0.045, 0.524, 0.532, -0.30, 0.045, 0.972, 0.980, A),   // livery stripe
    boxQ(-0.40, -0.28, -0.13, 0.13, 0.72, 0.96, DK),                                                // air intake
    mir(-1.40, 0.30, 0.40, 0.84, 0.12, 0.50, Bd),                                                   // sidepods
    mir(0.30, 0.40, 0.44, 0.80, 0.16, 0.44, DK),                                                    // sidepod intakes
    mir(0.55, 0.95, 0.36, 0.38, 0.10, 0.40, CARBON), mir(0.90, 1.30, 0.50, 0.52, 0.10, 0.34, CARBON),  // bargeboards
    boxQ(2.60, 3.02, -0.97, 0.97, 0.06, 0.095, CARBON), boxQ(2.50, 2.72, -0.90, 0.90, 0.12, 0.15, A), boxQ(2.40, 2.56, -0.86, 0.86, 0.17, 0.20, CARBON),   // front wing
    mir(2.38, 3.05, 0.93, 0.99, 0.04, 0.30, CARBON), mir(2.55, 3.00, 0.935, 0.985, 0.30, 0.32, A),   // front wing endplates
    boxQ(0.12, 0.70, -0.20, 0.20, 0.66, 0.70, DK),                                                  // cockpit opening
    boxQ(0.20, 0.52, -0.12, 0.12, 0.64, 0.88, HEL), boxQ(0.42, 0.53, -0.11, 0.11, 0.74, 0.82, DK),  // helmet, visor
    boxQ(0.86, 0.93, -0.025, 0.025, 0.62, 0.92, CARBON), mir(-0.05, 0.92, 0.17, 0.21, 0.86, 0.91, CARBON), mir(-0.12, -0.04, 0.17, 0.21, 0.66, 0.88, CARBON),   // halo
    mir(0.74, 0.84, 0.58, 0.68, 0.66, 0.78, A),                                                     // mirrors
    boxQ(-2.58, -2.12, -0.53, 0.53, 0.84, 0.89, CARBON), boxQ(-2.55, -2.22, -0.53, 0.53, 0.96, 1.00, A), boxQ(-2.52, -2.34, -0.35, 0.35, 0.55, 0.58, CARBON), boxQ(-2.34, -2.18, -0.05, 0.05, 0.40, 0.85, CARBON),   // rear wing, beam wing, pylon
    mir(-2.62, -2.02, 0.50, 0.56, 0.34, 1.04, CARBON), mir(-2.50, -2.10, 0.505, 0.555, 1.00, 1.06, A),    // rear endplates
    boxQ(-2.64, -2.58, -0.07, 0.07, 0.46, 0.52, RED),                                               // rear light
    mir(1.58, 1.64, 0.22, 0.64, 0.37, 0.39, SIL), mir(1.52, 1.58, 0.22, 0.64, 0.20, 0.22, SIL),      // front wishbones
    mir(-1.88, -1.82, 0.22, 0.66, 0.40, 0.42, SIL), mir(-1.95, -1.89, 0.22, 0.66, 0.22, 0.24, SIL),  // rear wishbones
    wheelP(1.75, 0.78, 0.33, 0.15, 1, A), wheelP(1.75, -0.78, 0.33, 0.15, -1, A), wheelP(-1.85, 0.80, 0.355, 0.20, 1, A), wheelP(-1.85, -0.80, 0.355, 0.20, -1, A));
  return (CARP[k] = parts); }
function carFacesPro(x, y, psi, k){ const cs = Math.cos(psi), sn = Math.sin(psi), W = (u, w, z) => [x + cs * u - sn * w, y + sn * u + cs * w, z];
  return carModelPro(k).map(([vs, rgb, bias]) => { const pw = vs.map(q => W(q[0], q[1], q[2])); return [pw, shade(rgb, pw), bias || 0]; }); }

// ---- instruments: speed and pedals of both cars, the time the RL lap is ahead
function tag(text, col, lx, ly, lu){ ctx.font = "600 " + (11 * lu) + "px " + TXT; ctx.textAlign = "center"; const tw = ctx.measureText(text).width + 14 * lu;
  ctx.fillStyle = "rgba(255,255,255,.94)"; ctx.fillRect(lx - tw / 2, ly - 15 * lu, tw, 19 * lu); ctx.fillStyle = col; ctx.fillRect(lx - tw / 2, ly - 15 * lu, 3 * lu, 19 * lu); ctx.fillStyle = "#111"; ctx.fillText(text, lx + 1 * lu, ly - 1 * lu); }
function curPlace(p){ const C = D.coach; if (!C) return null; let cur = null; for (const pl of C.places){ if (p >= pl.a) cur = pl; else break; } return cur && p < cur.b ? cur : null; }
function proHud(st){ const u = UI * (HASH.hud ? parseFloat(HASH.hud) : 0.72), x0 = 12 * UI, y0 = 12 * UI, w = 212 * u, rh = 24 * u, h = 3 * rh + 28 * u; ctx.textAlign = "left";
  ctx.fillStyle = "rgba(255,255,255,.93)"; ctx.fillRect(x0, y0, w, h); ctx.strokeStyle = "rgba(0,0,0,.16)"; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, y0 + 0.5, w, h);
  ctx.font = "600 " + (8 * u) + "px " + TXT; ctx.fillStyle = "#6b7280"; const cx = [x0 + 70 * u, x0 + 132 * u, x0 + 172 * u];
  ctx.fillText("SPEED", cx[0], y0 + 14 * u); ctx.fillText("BRAKE", cx[1], y0 + 14 * u); ctx.fillText("THROTTLE", cx[2] - 3 * u, y0 + 14 * u);
  ORDER.forEach((k, r) => { const y = y0 + 20 * u + (r + 1) * rh - 7 * u, s = st[k]; ctx.fillStyle = COL[k]; ctx.beginPath(); ctx.arc(x0 + 11 * u, y - 5 * u, 4.6 * u, 0, 6.2832); ctx.fill();
    ctx.fillStyle = "#111"; ctx.font = "600 " + (11 * u) + "px " + TXT; ctx.fillText(SHORT[k], x0 + 22 * u, y);
    ctx.font = "600 " + (16 * u) + "px " + TXT; ctx.fillText((s.v * 3.6).toFixed(0), cx[0], y + 1 * u); ctx.font = (7.5 * u) + "px " + TXT; ctx.fillStyle = "#6b7280"; ctx.fillText("km/h", cx[0] + 28 * u, y);
    ctx.fillStyle = "#e5e7eb"; ctx.fillRect(cx[1], y - 9 * u, 34 * u, 9 * u); ctx.fillRect(cx[2], y - 9 * u, 34 * u, 9 * u);
    ctx.fillStyle = "#c0392b"; ctx.fillRect(cx[1], y - 9 * u, 34 * u * Math.min(1, s.br), 9 * u); ctx.fillStyle = "#1e8449"; ctx.fillRect(cx[2], y - 9 * u, 34 * u * Math.min(1, s.th), 9 * u); });
  const dl = D.laps.driver, kl = D.laps.keep, p = st[camK()].p, pl = curPlace(p), A = pl ? pl.a : (sec ? sec.a : 0), B = pl ? pl.b : (sec ? sec.b : D.L), gap = q => tAtP(dl, q) - tAtP(kl, q);
  const tm = gap(B) - gap(A), mt = pl && pl.text ? /(?:lose|gain) ([0-9.]+) s/.exec(pl.text) : null, tot = mt ? parseFloat(mt[1]) : tm, g0 = p < A ? 0 : gap(p) - gap(A), gg = tm > 0.05 ? g0 * tot / tm : g0, yb = y0 + 20 * u + 3 * rh - 4 * u;
  ctx.strokeStyle = "rgba(0,0,0,.12)"; ctx.beginPath(); ctx.moveTo(x0 + 8 * u, yb - 14 * u); ctx.lineTo(x0 + w - 8 * u, yb - 14 * u); ctx.stroke();
  ctx.font = (9 * u) + "px " + TXT; ctx.fillStyle = "#374151"; ctx.fillText("Time gained in the section", x0 + 11 * u, yb - 1 * u);
  ctx.font = "600 " + (12.5 * u) + "px " + TXT; ctx.fillStyle = gg >= 0 ? COL.keep : "#374151"; ctx.fillText((gg >= 0 ? "" : "\u2212") + Math.abs(gg).toFixed(2) + " s", x0 + 132 * u, yb);
  ctx.font = (8.5 * u) + "px " + TXT; ctx.fillStyle = "#6b7280"; ctx.fillText("of " + tot.toFixed(2) + " s", x0 + 172 * u, yb);
  const bx = x0 + 11 * u, bw = w - 22 * u, by = yb + 6 * u; ctx.fillStyle = "#e5e7eb"; ctx.fillRect(bx, by, bw, 3.5 * u); ctx.fillStyle = COL.keep; ctx.fillRect(bx, by, bw * Math.max(0, Math.min(1, tot > 0 ? gg / tot : 0)), 3.5 * u); }

// ---- the track map above the view: the section in view is marked, both cars are dots
let PBB = null;
function proMap(st){ const u = UI, W = cv.width, mw = 178 * u, mh = 134 * u, mx = W - mw - 12 * u, my = 12 * u, n = T.s.length;
  ctx.fillStyle = "rgba(255,255,255,.93)"; ctx.fillRect(mx, my, mw, mh); ctx.strokeStyle = "rgba(0,0,0,.16)"; ctx.lineWidth = 1; ctx.strokeRect(mx + 0.5, my + 0.5, mw, mh);
  if (!PBB){ let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9; for (let i = 0; i < n; i++){ x0 = Math.min(x0, T.xl[i], T.xr[i]); x1 = Math.max(x1, T.xl[i], T.xr[i]); y0 = Math.min(y0, T.yl[i], T.yr[i]); y1 = Math.max(y1, T.yl[i], T.yr[i]); } PBB = [x0, x1, y0, y1]; }
  const [bx0, bx1, by0, by1] = PBB, pad = 12 * u, sc = Math.min((mw - 2 * pad) / (bx1 - bx0), (mh - 2 * pad - 10 * u) / (by1 - by0)), ox = mx + (mw - (bx1 - bx0) * sc) / 2, oy = my + pad + (mh - 2 * pad - 10 * u - (by1 - by0) * sc) / 2;
  const mp = i => [ox + ((T.xl[i] + T.xr[i]) / 2 - bx0) * sc, oy + (by1 - (T.yl[i] + T.yr[i]) / 2) * sc];
  const stroke = (a, b, col, lw) => { ctx.beginPath(); for (let i = a; i <= b; i += 2){ const [X, Y] = mp(i); i === a ? ctx.moveTo(X, Y) : ctx.lineTo(X, Y); } const [X, Y] = mp(b); ctx.lineTo(X, Y); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineJoin = "round"; ctx.lineCap = "round"; ctx.stroke(); };
  stroke(0, n - 1, "#9aa1aa", 5.2 * u); stroke(0, n - 1, "#eceef1", 3.4 * u);
  if (sec){ const a = sIdx(sec.a), b = sIdx(sec.b); stroke(a, b, "#1b2a41", 5.2 * u); stroke(a, b, "#ffd24a", 2.6 * u); }
  for (const k of ORDER){ if (!on[k]) continue; const i = sIdx(st[k].p), [X, Y] = mp(i); ctx.beginPath(); ctx.arc(X, Y, 4.6 * u, 0, 6.2832); ctx.fillStyle = COL[k]; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.6 * u; ctx.stroke(); }
  const C = D.coach; let lab = ""; if (C){ let cur = null; const p = st[camK()].p; for (const pl of C.places){ if (p >= pl.a) cur = pl; else break; } if (cur && p < cur.b) lab = cur.label.replace(/^(Turn \d+) /, "$1 \u00b7 "); }
  ctx.font = "600 " + (8.5 * u) + "px " + TXT; ctx.fillStyle = "#1b2a41"; ctx.textAlign = "left"; ctx.fillText(lab.toUpperCase(), mx + 9 * u, my + mh - 7 * u); ctx.textAlign = "right"; ctx.font = (7.5 * u) + "px " + TXT; ctx.fillStyle = "#6b7280"; ctx.fillText("t = " + Math.max(0, t).toFixed(1) + " s", mx + mw - 8 * u, my + mh - 7 * u); ctx.textAlign = "left"; }

// ---- the scene
function drawChasePro(st){ const W = cv.width, H = cv.height, u = UI; setCam(st); const ck = camK(), yH = H * YC - FPX * Math.tan(C.pitch);
  let g = ctx.createLinearGradient(0, 0, 0, Math.max(60, yH)); g.addColorStop(0, "#5a90c8"); g.addColorStop(0.7, "#a8c5e0"); g.addColorStop(1, "rgb(" + HAZE.join(",") + ")"); ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  for (let k = 0; k < 10; k++){ const az = k * 0.72 + 0.25, da = ((az - C.yaw + Math.PI * 3) % (2 * Math.PI)) - Math.PI; if (Math.abs(da) > 1.3) continue;
    const X = W / 2 - FPX * Math.tan(da), Y = yH - FPX * Math.tan(0.07 + 0.2 * hz(k + 3)), rx = FPX * (0.16 + 0.22 * hz(k + 9)), ry = rx * 0.22, cg = ctx.createRadialGradient(X, Y, 0, X, Y, rx);
    cg.addColorStop(0, "rgba(255,255,255,.62)"); cg.addColorStop(1, "rgba(255,255,255,0)"); ctx.save(); ctx.translate(X, Y); ctx.scale(1, ry / rx); ctx.translate(-X, -Y); ctx.fillStyle = cg; ctx.beginPath(); ctx.arc(X, Y, rx, 0, 6.2832); ctx.fill(); ctx.restore(); }
  const th = FPX * 0.034;
  for (let layer = 0; layer < 2; layer++){ ctx.beginPath(); ctx.moveTo(0, yH + 3); for (let x = 0; x <= W; x += 4){ const az = C.yaw - Math.atan((x - W / 2) / FPX), nn = hz(Math.floor(az * 60) + layer * 91) * 0.6 + hz(Math.floor(az * 18) + 5 + layer * 13) * 0.4;
      ctx.lineTo(x, yH - th * (0.45 + nn) * (layer ? 0.75 : 1.3)); } ctx.lineTo(W, yH + 3); ctx.closePath(); ctx.fillStyle = layer ? "rgb(76,110,88)" : "rgb(134,160,154)"; ctx.fill(); }
  const gg = ctx.createLinearGradient(0, Math.max(0, yH), 0, H); gg.addColorStop(0, "#a2bb99"); gg.addColorStop(1, "#6a9059"); ctx.fillStyle = gg; ctx.fillRect(0, Math.max(0, yH), W, H);
  const ps = st[ck].p, i0 = Math.max(0, Math.floor((ps - 40) / 1.554)), i1 = Math.min(T.s.length - 1, Math.ceil((ps + 340) / 1.554)), N = trackN(), K = kerbs();
  for (let i = i1 - 1; i >= i0; i--){ const band = Math.floor(T.s[i] / 16) % 2, c1 = band ? [120, 158, 105] : [109, 149, 97], c2 = band ? [102, 138, 89] : [94, 129, 83];
    for (const side of [1, -1]){ const ex = side > 0 ? T.xl : T.xr, ey = side > 0 ? T.yl : T.yr, nx = N[2 * i] * side, ny = N[2 * i + 1] * side, mx = N[2 * i + 2] * side, my = N[2 * i + 3] * side;
      const qa = (o0, o1, col) => wq([[ex[i] + nx * o0, ey[i] + ny * o0, 0], [ex[i + 1] + mx * o0, ey[i + 1] + my * o0, 0], [ex[i + 1] + mx * o1, ey[i + 1] + my * o1, 0], [ex[i] + nx * o1, ey[i] + ny * o1, 0]], col);
      qa(0, 12, c1); qa(12, 70, c2); } }
  for (let i = i1 - 1; i >= i0; i--){ const band = Math.floor(T.s[i] / 7) % 2, nz = (hz(i) - 0.5) * 5, base = (band ? [77, 78, 83] : [70, 71, 76]).map(v => v + nz);
    wq([[T.xl[i], T.yl[i], 0], [T.xr[i], T.yr[i], 0], [T.xr[i + 1], T.yr[i + 1], 0], [T.xl[i + 1], T.yl[i + 1], 0]], base); }
  for (let i = i1 - 1; i >= i0; i--) for (const side of [1, -1]){ const ex = side > 0 ? T.xl : T.xr, ey = side > 0 ? T.yl : T.yr, nx = N[2 * i] * side, ny = N[2 * i + 1] * side, mx = N[2 * i + 2] * side, my = N[2 * i + 3] * side;
    const strip = (o0, o1, col) => wq([[ex[i] + nx * o0, ey[i] + ny * o0, 0.01], [ex[i + 1] + mx * o0, ey[i + 1] + my * o0, 0.01], [ex[i + 1] + mx * o1, ey[i + 1] + my * o1, 0.01], [ex[i] + nx * o1, ey[i] + ny * o1, 0.01]], col);
    strip(-0.32, -0.08, [238, 238, 238]); if (K[i]) strip(0, 1.25, Math.floor(T.s[i] / 3) % 2 ? [200, 16, 46] : [244, 244, 244]); }
  // racing lines as ribbons on the asphalt
  for (const k of ORDER){ if (!on[k] || !$("trail").checked) continue; const lap = D.laps[k], a = idx(lap, ps - 30), b = Math.min(lap.p.length - 1, idx(lap, ps + 170));
    for (let j = b - 1; j >= a; j--){ const dx = lap.x[j + 1] - lap.x[j], dy = lap.y[j + 1] - lap.y[j], m = Math.hypot(dx, dy) || 1, nx = -dy / m * 0.13, ny = dx / m * 0.13;
      wq([[lap.x[j] + nx, lap.y[j] + ny, 0.03], [lap.x[j + 1] + nx, lap.y[j + 1] + ny, 0.03], [lap.x[j + 1] - nx, lap.y[j + 1] - ny, 0.03], [lap.x[j] - nx, lap.y[j] - ny, 0.03]], k === "driver" ? [232, 232, 236] : [255, 150, 60], k === "driver" ? 0.6 : 0.75); } }
  // where each lap starts to brake in the section in view
  const marks = []; if (sec) for (const k of ORDER){ const pb = brakeOnset(D.laps[k], sec.a, sec.b); if (pb == null) continue; const i = Math.min(sIdx(pb), T.s.length - 2);
    wq([[T.xl[i], T.yl[i], 0.02], [T.xr[i], T.yr[i], 0.02], [T.xr[i + 1], T.yr[i + 1], 0.02], [T.xl[i + 1], T.yl[i + 1], 0.02]], k === "driver" ? [240, 240, 244] : [255, 150, 60], 0.8);
    marks.push({k, x: T.xl[i] + N[2 * i] * 2.2, y: T.yl[i] + N[2 * i + 1] * 2.2}); }
  // the cars
  const cars = []; for (const k of ORDER){ if (!on[k]) continue; const lap = D.laps[k], s = st[k], a = posAtP(lap, s.p - 1.5), b = posAtP(lap, s.p + 1.5), psi = Math.atan2(b.y - a.y, b.x - a.x), c = toCam(s.x, s.y, 0.7); cars.push({k, s, psi, d: c[2]}); }
  cars.sort((p, q) => q.d - p.d);
  for (const c of cars){ if (c.d < NEAR + 0.5) continue; const ghost = c.k === "keep", faces = carFacesPro(c.s.x, c.s.y, c.psi, c.k).map(([vs, col, bias]) => [vs.map(p => toCam(p[0], p[1], p[2])), col, bias]);
    const dk = f => f[0].reduce((a, v) => a + v[2], 0) / f[0].length - f[2]; faces.sort((p, q) => dk(q) - dk(p));
    const sh = clipPoly(carShadow(c.s.x, c.s.y, c.psi).map(p => toCam(p[0], p[1], p[2]))); if (sh.length >= 3){ pPath(sh); ctx.fillStyle = ghost ? "rgba(0,0,0,.10)" : "rgba(0,0,0,.34)"; ctx.fill(); }
    ctx.globalAlpha = ghost ? 0.52 : 1; for (const [cs, col] of faces){ const q = clipPoly(cs); if (q.length < 3) continue; pPath(q); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = ghost ? "rgba(120,50,0,.55)" : "rgba(0,0,0,.42)"; ctx.lineWidth = Math.max(0.7, 0.5 * u); ctx.stroke(); }
    ctx.globalAlpha = 1; }
  // labels
  const lu = u * 1.0;
  for (const m of marks){ const c = toCam(m.x, m.y, 1.5); if (c[2] < NEAR + 2 || c[2] > 160) continue; const [X, Y] = sp(c); tag(m.k === "driver" ? "Driver brakes" : "RL lap brakes", COL[m.k], X, Y, lu * 0.85); }
  for (const c of cars){ if (c.d < NEAR + 0.5) continue; const side = c.k === "keep" ? -1 : 1, off = (c.k === "keep" ? 1.7 : 1.7) * side, [X, Y] = sp(toCam(c.s.x - Math.sin(c.psi) * off, c.s.y + Math.cos(c.psi) * off, 1.0));
    ctx.font = "600 " + (11 * lu) + "px " + TXT; const tw = ctx.measureText(SHORT[c.k]).width + 14 * lu; tag(SHORT[c.k], COL[c.k], X + side * (-1) * 0 + (side > 0 ? -tw / 2 : tw / 2), Y, lu); }
  proHud(st); proMap(st); syncCtl(); }

window.addEventListener("keydown", e => { if (!PAPER) return; if (e.key === "ArrowRight") t += 0.1; else if (e.key === "ArrowLeft") t -= 0.1; else if (e.key === "ArrowUp") t += 1; else if (e.key === "ArrowDown") t -= 1;
  else if (e.key === " "){ $("play").click(); e.preventDefault(); return; } else return; const [t0, t1] = tRange(); t = Math.max(t0, Math.min(t1, t)); draw(); });

// ---- play controls: a small bar that shows only while the mouse is at the very bottom edge of the window (never over the picture otherwise); space and the arrow keys work always
const ctl = document.createElement("div"); ctl.id = "ctl";
ctl.innerHTML = '<button id="cplay" tabindex="-1">\u25B6</button><input id="cscr" type="range" min="0" max="1000" value="0" tabindex="-1"><select id="crate" tabindex="-1"><option value="0.25">0.25\u00d7</option><option value="0.5">0.5\u00d7</option><option value="1" selected>1\u00d7</option></select>';
document.body.appendChild(ctl);
function syncCtl(){ $("cplay").textContent = playing ? "\u275A\u275A" : "\u25B6"; const [a, b] = tRange(); $("cscr").value = Math.round(1000 * (t - a) / (b - a)); }
$("cplay").onclick = e => { $("play").click(); e.target.blur(); syncCtl(); };
$("cscr").oninput = e => { const [a, b] = tRange(); t = a + e.target.value / 1000 * (b - a); draw(); };
$("crate").onchange = e => { $("rate").value = e.target.value; e.target.blur(); };
window.addEventListener("mousemove", e => ctl.classList.toggle("show", !HASH.noctl && e.clientY > window.innerHeight - 64));
document.documentElement.addEventListener("mouseleave", () => ctl.classList.remove("show"));
