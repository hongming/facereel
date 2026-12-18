"""Self-contained offline HTML report template (no CDN, no external fonts/scripts)."""

REPORT_HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="dark">
<meta name="referrer" content="no-referrer">
<title>FaceReel · 本地人脸参考检索报告</title>
<style>
:root {
  --bg: #07070a;
  --surface: rgba(28, 28, 34, .72);
  --surface-2: rgba(255, 255, 255, .045);
  --surface-3: rgba(255, 255, 255, .075);
  --line: rgba(255, 255, 255, .085);
  --line-strong: rgba(255, 255, 255, .16);
  --text: #f5f5f7;
  --muted: #a1a1aa;
  --faint: #71717a;
  --blue: #0a84ff;
  --blue-soft: rgba(10, 132, 255, .16);
  --strong: #30d158;
  --strong-soft: rgba(48, 209, 88, .15);
  --review: #ff9f0a;
  --review-soft: rgba(255, 159, 10, .15);
  --danger: #ff453a;
  --radius-xl: 28px;
  --radius-lg: 20px;
  --radius: 14px;
  --shadow-lg: 0 28px 70px rgba(0, 0, 0, .5);
  --shadow-md: 0 12px 32px rgba(0, 0, 0, .35);
  --font: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  min-height: 100vh;
  background: var(--bg);
  color: var(--text);
  font-family: var(--font);
  font-size: 15px;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}
body.no-scroll { overflow: hidden; }
body::before {
  content: "";
  position: fixed;
  inset: 0;
  z-index: -1;
  pointer-events: none;
  background:
    radial-gradient(900px 520px at 8% -8%, rgba(10, 132, 255, .22), transparent 62%),
    radial-gradient(760px 480px at 96% 4%, rgba(191, 90, 242, .17), transparent 64%),
    radial-gradient(800px 560px at 50% 110%, rgba(48, 209, 88, .09), transparent 65%),
    linear-gradient(180deg, #09090d 0%, #07070a 55%, #050507 100%);
}
img, video { max-width: 100%; display: block; }
button, select { font: inherit; color: inherit; }
button { cursor: pointer; }
:focus-visible { outline: 2px solid var(--blue); outline-offset: 3px; border-radius: 8px; }
[hidden] { display: none !important; }
.muted { color: var(--muted); }
.small { font-size: 12.5px; }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* ---------- top bar ---------- */
.topbar {
  max-width: 1320px;
  margin: 0 auto;
  padding: 26px 32px 10px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand-mark {
  width: 38px; height: 38px; border-radius: 12px;
  display: grid; place-items: center;
  background: linear-gradient(145deg, #2c8cff, #0a5bd6 55%, #6a5cff);
  box-shadow: 0 8px 24px rgba(10, 132, 255, .38), inset 0 1px 0 rgba(255, 255, 255, .28);
}
.brand-mark svg { width: 22px; height: 22px; }
.brand-name { font-size: 18px; font-weight: 700; letter-spacing: -.02em; }
.brand-sub { font-size: 12px; color: var(--muted); margin-top: -2px; }
.top-meta { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.pill {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 6px 12px; border-radius: 999px;
  background: var(--surface-2); border: 1px solid var(--line);
  font-size: 12px; color: var(--muted); white-space: nowrap;
}
.pill .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--strong); box-shadow: 0 0 0 3px rgba(48, 209, 88, .15); }

main { max-width: 1320px; margin: 0 auto; padding: 14px 32px 72px; }

/* ---------- hero ---------- */
.hero {
  display: grid;
  grid-template-columns: minmax(250px, 320px) minmax(0, 1fr);
  gap: 28px;
  padding: 28px;
  border-radius: var(--radius-xl);
  background: linear-gradient(150deg, rgba(40, 40, 48, .78), rgba(20, 20, 25, .66));
  border: 1px solid var(--line);
  box-shadow: var(--shadow-lg), inset 0 1px 0 rgba(255, 255, 255, .06);
  -webkit-backdrop-filter: blur(22px); backdrop-filter: blur(22px);
}
.hero-profile { display: flex; align-items: center; gap: 20px; min-width: 0; }
.avatar {
  flex: none; width: 104px; height: 104px; border-radius: 28px; overflow: hidden;
  background: linear-gradient(145deg, #2a2a33, #15151a);
  border: 1px solid var(--line-strong);
  box-shadow: 0 14px 34px rgba(0, 0, 0, .45), inset 0 1px 0 rgba(255, 255, 255, .1);
  display: grid; place-items: center;
}
.avatar img { width: 100%; height: 100%; object-fit: cover; }
.avatar-fallback { font-size: 30px; font-weight: 700; color: var(--faint); letter-spacing: -.03em; }
.eyebrow { margin: 0 0 4px; font-size: 11.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--blue); font-weight: 600; }
.hero h1 { margin: 0; font-size: clamp(24px, 3vw, 32px); line-height: 1.12; letter-spacing: -.03em; font-weight: 700; overflow-wrap: anywhere; }
.hero-profile p { margin: 6px 0 0; }
.stat-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; align-content: center; }
.stat {
  min-width: 0; padding: 15px 16px 14px; border-radius: 18px;
  background: var(--surface-2); border: 1px solid rgba(255, 255, 255, .06);
}
.stat .label { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 6px; white-space: nowrap; }
.stat .value { font-size: clamp(22px, 2.3vw, 30px); font-weight: 650; letter-spacing: -.035em; line-height: 1.15; margin-top: 5px; font-variant-numeric: tabular-nums; }
.stat .value small { font-size: 13px; font-weight: 500; color: var(--muted); letter-spacing: 0; margin-left: 2px; }
.stat .sub { font-size: 11.5px; color: var(--faint); margin-top: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stat.accent { background: linear-gradient(150deg, rgba(10, 132, 255, .2), rgba(10, 132, 255, .06)); border-color: rgba(10, 132, 255, .26); }

/* ---------- notice / legend ---------- */
.notice {
  margin-top: 16px; padding: 14px 20px; border-radius: var(--radius-lg);
  background: rgba(255, 255, 255, .032); border: 1px solid var(--line);
  display: flex; align-items: center; justify-content: space-between; gap: 12px 22px; flex-wrap: wrap;
}
.legend { display: flex; align-items: center; gap: 10px 16px; flex-wrap: wrap; font-size: 12.5px; color: var(--text); }
.legend .item { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; flex: none; }
.dot.strong { background: var(--strong); }
.dot.review { background: var(--review); }
.dot.none { background: #63636b; }
.notice p { margin: 0; flex: 1 1 320px; text-align: right; }

/* ---------- toolbar ---------- */
.toolbar {
  position: sticky; top: 12px; z-index: 20;
  margin-top: 18px; padding: 10px 12px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  border-radius: 999px; background: rgba(18, 18, 23, .78);
  border: 1px solid var(--line);
  -webkit-backdrop-filter: blur(22px) saturate(150%); backdrop-filter: blur(22px) saturate(150%);
  box-shadow: 0 14px 36px rgba(0, 0, 0, .35);
}
.segmented { display: flex; gap: 4px; padding: 4px; border-radius: 999px; background: rgba(255, 255, 255, .05); flex-wrap: wrap; }
.segmented button {
  display: inline-flex; align-items: center; gap: 7px;
  border: 0; background: transparent; color: var(--muted);
  padding: 8px 15px; border-radius: 999px; font-size: 13px; font-weight: 550;
  transition: background .18s ease, color .18s ease;
}
.segmented button:hover { color: var(--text); background: rgba(255, 255, 255, .06); }
.segmented button.active { background: #f5f5f7; color: #111114; }
.segmented button span { font-size: 11.5px; font-variant-numeric: tabular-nums; opacity: .62; }
.sort-control { display: flex; align-items: center; gap: 9px; font-size: 12.5px; color: var(--muted); padding-right: 8px; white-space: nowrap; }
.sort-control select {
  appearance: none; -webkit-appearance: none;
  background: rgba(255, 255, 255, .06) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'%3E%3Cpath d='M1 1l4 4 4-4' fill='none' stroke='%23a1a1aa' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E") no-repeat right 12px center;
  border: 1px solid var(--line); border-radius: 999px;
  padding: 8px 32px 8px 14px; color: var(--text); font-size: 13px; cursor: pointer;
}
.sort-control select option { background: #1c1c21; color: var(--text); }

/* ---------- sections ---------- */
.results-section { margin-top: 34px; }
.section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; padding: 0 4px; }
.section-head h2 { margin: 0; font-size: 21px; font-weight: 700; letter-spacing: -.025em; }
.section-head p { margin: 0; font-size: 12.5px; }

/* ---------- image gallery ---------- */
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(228px, 1fr)); gap: 20px 18px; }
.card { min-width: 0; border: 0; background: transparent; padding: 0; text-align: left; color: inherit; }
.card .thumb {
  position: relative; aspect-ratio: 4 / 3; border-radius: var(--radius-lg); overflow: hidden;
  background: #141418; border: 1px solid var(--line);
  box-shadow: 0 10px 26px rgba(0, 0, 0, .28);
  transition: transform .28s cubic-bezier(.2, .7, .2, 1), box-shadow .28s ease, border-color .28s ease;
  cursor: zoom-in;
}
.card:hover .thumb, .card:focus-visible .thumb { transform: translateY(-4px) scale(1.012); box-shadow: 0 20px 42px rgba(0, 0, 0, .48); border-color: var(--line-strong); }
.card .thumb img { width: 100%; height: 100%; object-fit: cover; transition: transform .5s cubic-bezier(.2, .7, .2, 1); }
.card:hover .thumb img { transform: scale(1.045); }
.card .thumb::after {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(180deg, rgba(0, 0, 0, .32) 0%, transparent 28%, transparent 66%, rgba(0, 0, 0, .5) 100%);
}
.thumb .badge { position: absolute; top: 10px; left: 10px; z-index: 2; background: rgba(8, 8, 12, .74); -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px); border-color: transparent; }
.thumb .sim-chip {
  position: absolute; right: 10px; bottom: 10px; z-index: 2;
  display: inline-flex; align-items: baseline; gap: 5px;
  padding: 5px 10px; border-radius: 999px; background: rgba(8, 8, 12, .74);
  -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px);
  font-family: var(--mono); font-size: 13px; font-weight: 600; color: #fff;
}
.thumb .sim-chip small { font-family: var(--font); font-size: 10.5px; font-weight: 500; color: rgba(255, 255, 255, .65); }
.noimg { position: absolute; inset: 0; display: grid; place-items: center; color: var(--faint); font-size: 12.5px; background: repeating-linear-gradient(135deg, rgba(255,255,255,.03) 0 10px, transparent 10px 20px), #111116; }
.card-body { padding: 11px 4px 0; }
.card-title { margin: 0; font-size: 13.5px; font-weight: 600; letter-spacing: -.01em; line-height: 1.4; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow-wrap: anywhere; }
.card-meta { display: flex; align-items: center; gap: 6px 12px; flex-wrap: wrap; margin-top: 5px; font-size: 11.5px; color: var(--muted); }
.card-meta .sep { width: 3px; height: 3px; border-radius: 50%; background: var(--faint); }

.badge {
  display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
  padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600; line-height: 1.45;
  border: 1px solid transparent;
}
.badge.strong { color: #7eea92; background: var(--strong-soft); border-color: rgba(48, 209, 88, .3); }
.badge.review { color: #ffbe5c; background: var(--review-soft); border-color: rgba(255, 159, 10, .32); }
.badge.neutral { color: var(--muted); background: var(--surface-2); border-color: var(--line); }
.badge .dot { width: 6px; height: 6px; }

/* ---------- video cards ---------- */
.video-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(390px, 1fr)); gap: 20px; align-items: start; }
.video-card {
  min-width: 0; border-radius: var(--radius-xl); padding: 14px;
  background: linear-gradient(160deg, rgba(36, 36, 43, .72), rgba(19, 19, 24, .7));
  border: 1px solid var(--line); box-shadow: var(--shadow-md), inset 0 1px 0 rgba(255, 255, 255, .05);
}
.video-card .thumb { border-radius: var(--radius-lg); }
.video-card .video-head { padding: 12px 4px 0; }
.video-title { margin: 0; font-size: 15px; font-weight: 650; letter-spacing: -.015em; overflow-wrap: anywhere; line-height: 1.35; }
.video-meta { display: flex; flex-wrap: wrap; gap: 4px 12px; margin-top: 5px; font-size: 11.5px; color: var(--muted); }
.segments { margin-top: 12px; display: flex; flex-direction: column; gap: 10px; }
.segment { padding: 12px 13px; border-radius: 16px; background: rgba(255, 255, 255, .038); border: 1px solid rgba(255, 255, 255, .065); }
.segment-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.segment-time { font-family: var(--mono); font-size: 13px; font-weight: 600; letter-spacing: -.01em; font-variant-numeric: tabular-nums; }
.segment-stats { display: flex; flex-wrap: wrap; gap: 4px 14px; margin-top: 8px; font-size: 12px; color: var(--muted); }
.segment-stats b { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }
.segment-hint { margin: 7px 0 0; font-size: 11.5px; color: #ffbe5c; opacity: .92; }
.clip-wrap { margin-top: 10px; }
.clip-wrap video { width: 100%; border-radius: 12px; background: #000; border: 1px solid var(--line); max-height: 340px; }
.clip-caption { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin-top: 6px; font-size: 11.5px; color: var(--faint); }
.clip-missing { margin-top: 10px; padding: 10px 12px; border-radius: 12px; border: 1px dashed var(--line-strong); color: var(--faint); font-size: 12px; }
.clip-missing.error { color: #ff9d96; border-color: rgba(255, 69, 58, .35); }
.shared-clip { margin-top: 9px; font-size: 11.5px; color: var(--muted); display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.shared-clip code { font-family: var(--mono); font-size: 11px; padding: 2px 7px; border-radius: 6px; background: rgba(255, 255, 255, .06); color: var(--text); overflow-wrap: anywhere; }

/* ---------- empty ---------- */
.empty {
  padding: 46px 24px; text-align: center; border-radius: var(--radius-xl);
  border: 1px dashed var(--line-strong); background: rgba(255, 255, 255, .022); color: var(--muted);
}
.empty svg { width: 36px; height: 36px; opacity: .5; margin-bottom: 10px; }
.empty h3 { margin: 0 0 6px; color: var(--text); font-size: 16px; font-weight: 650; }
.empty p { margin: 0 auto; max-width: 520px; font-size: 13px; }

/* ---------- insights ---------- */
.insights { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-top: 40px; }
.panel { padding: 22px 22px 20px; border-radius: var(--radius-xl); background: var(--surface); border: 1px solid var(--line); -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px); }
.panel h2 { margin: 0 0 4px; font-size: 16px; font-weight: 700; letter-spacing: -.02em; }
.panel .panel-sub { margin: 0 0 16px; font-size: 12px; color: var(--faint); }
.buckets { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; }
.bucket { padding: 11px 8px; border-radius: 14px; background: var(--surface-2); border: 1px solid rgba(255, 255, 255, .055); text-align: center; min-width: 0; }
.bucket .b-label { font-family: var(--mono); font-size: 11px; color: var(--muted); white-space: nowrap; }
.bucket .b-count { font-size: 21px; font-weight: 650; margin-top: 2px; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.bucket .b-ratio { font-size: 11px; color: var(--faint); font-variant-numeric: tabular-nums; }
.mini-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
.mini { padding: 11px 12px; border-radius: 14px; background: var(--surface-2); border: 1px solid rgba(255, 255, 255, .055); min-width: 0; }
.mini .m-label { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mini .m-val { font-size: 16px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; letter-spacing: -.01em; }
.perf-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 24px; margin: 0; }
.perf-row { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; padding: 9px 0; border-bottom: 1px solid rgba(255, 255, 255, .06); min-width: 0; }
.perf-row dt { color: var(--muted); font-size: 12.5px; white-space: nowrap; }
.perf-row dd { margin: 0; font-weight: 600; font-size: 13px; font-variant-numeric: tabular-nums; text-align: right; }
details.errors { margin-top: 18px; }
details.errors summary { cursor: pointer; font-weight: 600; font-size: 14px; color: #ffb4ae; list-style: none; display: flex; align-items: center; gap: 8px; }
details.errors summary::-webkit-details-marker { display: none; }
details.errors summary::before { content: "▸"; color: var(--faint); transition: transform .2s ease; }
details.errors[open] summary::before { transform: rotate(90deg); }
details.errors ul { margin: 12px 0 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 8px; max-height: 320px; overflow: auto; }
details.errors li { padding: 10px 12px; border-radius: 12px; background: rgba(255, 69, 58, .07); border: 1px solid rgba(255, 69, 58, .16); font-size: 12.5px; color: #ffc9c5; overflow-wrap: anywhere; }
details.errors li code { font-family: var(--mono); color: #fff; }

footer { margin-top: 42px; padding-top: 20px; border-top: 1px solid var(--line); display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--faint); }
footer p { margin: 0; }

/* ---------- lightbox ---------- */
.lightbox {
  position: fixed; inset: 0; z-index: 100;
  display: grid; grid-template-columns: 64px minmax(0, 1fr) 64px; align-items: center; gap: 12px;
  padding: 22px 20px;
  background: rgba(4, 4, 7, .86);
  -webkit-backdrop-filter: blur(26px) saturate(140%); backdrop-filter: blur(26px) saturate(140%);
  animation: lb-in .2s ease both;
}
@keyframes lb-in { from { opacity: 0; } to { opacity: 1; } }
.lb-figure { margin: 0; min-width: 0; display: flex; flex-direction: column; align-items: center; gap: 14px; max-height: calc(100vh - 44px); animation: lb-pop .26s cubic-bezier(.2, .8, .2, 1) both; }
@keyframes lb-pop { from { opacity: 0; transform: scale(.97) translateY(8px); } to { opacity: 1; transform: none; } }
.lb-figure img {
  max-width: 100%; max-height: calc(100vh - 190px); width: auto; height: auto;
  border-radius: 16px; background: #101014; object-fit: contain;
  box-shadow: 0 30px 80px rgba(0, 0, 0, .65), 0 0 0 1px rgba(255, 255, 255, .08);
}
.lb-caption { width: min(760px, 100%); padding: 14px 18px; border-radius: 18px; background: rgba(28, 28, 34, .86); border: 1px solid var(--line); box-shadow: var(--shadow-md); }
.lb-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.lb-head strong { font-size: 14px; font-weight: 650; overflow-wrap: anywhere; }
.lb-meta { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 9px; font-size: 12px; color: var(--muted); }
.lb-meta b { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }
.lb-close {
  position: fixed; top: 18px; right: 22px; z-index: 2;
  width: 40px; height: 40px; border-radius: 50%; border: 1px solid var(--line-strong);
  background: rgba(40, 40, 48, .78); color: var(--text); font-size: 22px; line-height: 1;
  display: grid; place-items: center; transition: background .18s ease, transform .18s ease;
}
.lb-close:hover { background: rgba(70, 70, 82, .9); transform: scale(1.05); }
.lb-nav {
  width: 48px; height: 48px; border-radius: 50%; border: 1px solid var(--line-strong);
  background: rgba(40, 40, 48, .78); color: var(--text); font-size: 30px; line-height: 1;
  display: grid; place-items: center; justify-self: center; transition: background .18s ease, transform .18s ease;
}
.lb-nav:hover { background: rgba(70, 70, 82, .92); transform: scale(1.06); }
.lb-nav:disabled { opacity: .25; cursor: default; transform: none; }
.lb-counter { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }

/* ---------- responsive ---------- */
@media (max-width: 1040px) {
  .hero { grid-template-columns: 1fr; gap: 22px; }
  .hero-profile { gap: 18px; }
  .insights { grid-template-columns: 1fr; }
}
@media (max-width: 720px) {
  .topbar { padding: 18px 16px 6px; }
  main { padding: 10px 16px 56px; }
  .hero { padding: 18px; border-radius: 24px; }
  .avatar { width: 76px; height: 76px; border-radius: 22px; }
  .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; }
  .stat { padding: 12px 13px; border-radius: 15px; }
  .stat .value { font-size: 25px; }
  .notice { padding: 12px 14px; border-radius: 18px; }
  .notice p { text-align: left; }
  .toolbar { top: 8px; border-radius: 22px; padding: 9px; }
  .segmented { width: 100%; justify-content: space-between; }
  .segmented button { padding: 8px 11px; font-size: 12.5px; flex: 1 1 auto; justify-content: center; }
  .sort-control { width: 100%; justify-content: space-between; padding: 0 4px 2px; }
  .gallery { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 11px; }
  .card-title { font-size: 12.5px; }
  .card-meta { font-size: 11px; gap: 4px 8px; }
  .video-grid { grid-template-columns: 1fr; }
  .buckets { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .mini-stats { grid-template-columns: 1fr; }
  .perf-list { grid-template-columns: 1fr; }
  .panel { padding: 18px 16px; border-radius: 22px; }
  .lightbox { grid-template-columns: 1fr; grid-template-rows: minmax(0, 1fr) auto; padding: 54px 12px 16px; gap: 8px; }
  .lb-figure { gap: 10px; max-height: 100%; }
  .lb-figure img { max-height: 58vh; }
  .lb-caption { padding: 12px 14px; }
  .lb-nav { position: fixed; bottom: 22px; width: 44px; height: 44px; font-size: 26px; }
  .lb-prev { left: 18px; }
  .lb-next { right: 18px; }
}
@media (max-width: 420px) {
  .gallery { grid-template-columns: 1fr 1fr; }
  .thumb .sim-chip small { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .001ms !important; transition-duration: .001ms !important; scroll-behavior: auto !important; }
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span class="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="3.1"/><path d="M12 2.8v3.1M12 18.1v3.1M2.8 12h3.1M18.1 12h3.1M5.5 5.5l2.2 2.2M16.3 16.3l2.2 2.2M18.5 5.5l-2.2 2.2M7.7 16.3l-2.2 2.2"/>
      </svg>
    </span>
    <div>
      <div class="brand-name">FaceReel</div>
      <div class="brand-sub">本地人脸参考素材检索 · 静态报告</div>
    </div>
  </div>
  <div class="top-meta">
    <span class="pill"><i class="dot"></i>仅本机处理 · 无云端上传</span>
    <span class="pill" id="generated-pill">生成时间 —</span>
  </div>
</header>

<main>
  <section class="hero" aria-label="检索概览">
    <div class="hero-profile">
      <div class="avatar" id="avatar">
        <span class="avatar-fallback" id="avatar-fallback">FR</span>
      </div>
      <div style="min-width:0">
        <p class="eyebrow">参考人物</p>
        <h1 id="ref-name">—</h1>
        <p class="muted small" id="ref-meta"></p>
        <p class="muted small" id="engine-meta"></p>
        <p class="muted small" id="source-meta" hidden></p>
      </div>
    </div>
    <div class="stat-grid" id="stat-grid" aria-live="polite"></div>
  </section>

  <section class="notice" aria-label="判定说明">
    <div class="legend" id="legend"></div>
    <p class="muted small" id="threshold-note"></p>
  </section>

  <section class="toolbar" aria-label="筛选与排序">
    <div class="segmented" role="group" aria-label="按候选级别筛选">
      <button type="button" data-filter="all" class="active" aria-pressed="true">全部 <span id="count-all">0</span></button>
      <button type="button" data-filter="strong" aria-pressed="false"><i class="dot strong"></i>高相似度候选 <span id="count-strong">0</span></button>
      <button type="button" data-filter="review" aria-pressed="false"><i class="dot review"></i>待人工复核 <span id="count-review">0</span></button>
    </div>
    <label class="sort-control" for="sort-select">排序
      <select id="sort-select">
        <option value="similarity-desc">相似度 高 → 低</option>
        <option value="similarity-asc">相似度 低 → 高</option>
        <option value="name-asc">文件名 A → Z</option>
        <option value="name-desc">文件名 Z → A</option>
      </select>
    </label>
  </section>

  <section class="results-section" aria-labelledby="images-heading">
    <div class="section-head">
      <h2 id="images-heading">命中图片</h2>
      <p class="muted" id="images-summary"></p>
    </div>
    <div id="images-grid" class="gallery"></div>
    <div id="images-empty" class="empty" hidden>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="14" rx="3"/><circle cx="9" cy="10.5" r="1.6"/><path d="M4 17l5-4 3.5 2.6L16 12l4 4"/></svg>
      <h3 id="images-empty-title">没有命中图片</h3>
      <p id="images-empty-text"></p>
    </div>
  </section>

  <section class="results-section" aria-labelledby="videos-heading">
    <div class="section-head">
      <h2 id="videos-heading">命中视频片段</h2>
      <p class="muted" id="videos-summary"></p>
    </div>
    <div id="videos-grid" class="video-grid"></div>
    <div id="videos-empty" class="empty" hidden>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="13" height="14" rx="3"/><path d="M16 10l5-3v10l-5-3"/></svg>
      <h3 id="videos-empty-title">没有命中视频片段</h3>
      <p id="videos-empty-text"></p>
    </div>
  </section>

  <section class="insights" aria-label="质量与性能">
    <div class="panel">
      <h2>人脸质量统计</h2>
      <p class="panel-sub">仅保存聚合数值，不保存无关人员的人脸裁剪图或特征向量。</p>
      <div class="buckets" id="buckets"></div>
      <div class="mini-stats" id="mini-stats"></div>
    </div>
    <div class="panel">
      <h2>性能概览</h2>
      <p class="panel-sub" id="perf-sub">本次实际运行测量值（非目标值）。</p>
      <dl class="perf-list" id="perf-list"></dl>
    </div>
  </section>

  <details class="panel errors" id="errors-panel" hidden>
    <summary>处理异常 <span class="muted small" id="errors-count"></span></summary>
    <ul id="errors-list"></ul>
  </details>

  <footer>
    <p>FaceReel MVP · 所有参考照片、素材、人脸特征与报告均只在本机处理，未调用任何云端 AI 服务或外部人脸识别 API。</p>
    <p>余弦相似度用于候选排序与人工复核，<strong>不是身份确认概率</strong>；默认阈值为实验参数，需用你自己的标注数据验证。原始素材未被修改或删除。</p>
    <p id="footer-engine"></p>
  </footer>
</main>

<div id="lightbox" class="lightbox" hidden role="dialog" aria-modal="true" aria-label="大图预览">
  <button type="button" class="lb-close" id="lb-close" aria-label="关闭预览">×</button>
  <button type="button" class="lb-nav lb-prev" id="lb-prev" aria-label="上一项">‹</button>
  <figure class="lb-figure">
    <img id="lb-img" alt="">
    <figcaption class="lb-caption">
      <div class="lb-head"><span id="lb-level" class="badge"></span><strong id="lb-title"></strong><span class="lb-counter" id="lb-counter"></span></div>
      <div class="lb-meta" id="lb-meta"></div>
    </figcaption>
  </figure>
  <button type="button" class="lb-nav lb-next" id="lb-next" aria-label="下一项">›</button>
</div>

<script id="report-data" type="application/json">__REPORT_JSON__</script>
<script>
(function () {
  "use strict";
  var data = JSON.parse(document.getElementById("report-data").textContent);
  var run = data.run || {};
  var stats = data.stats || {};
  var quality = data.quality || {};
  var perf = data.performance || {};
  var images = Array.isArray(data.images) ? data.images : [];
  var videos = Array.isArray(data.videos) ? data.videos : [];
  var lev = { strong: "高相似度候选", review: "待人工复核" };

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function asset(rel) {
    if (!rel) return "";
    return "../" + String(rel).split("/").map(encodeURIComponent).join("/");
  }
  function fmtNum(v, d) {
    if (v === null || v === undefined || isNaN(Number(v))) return "—";
    return Number(v).toFixed(d === undefined ? 3 : d);
  }
  function fmtSec(v, d) {
    if (v === null || v === undefined || isNaN(Number(v))) return "—";
    return Number(v).toFixed(d === undefined ? 1 : d) + " 秒";
  }
  function fmtClock(sec, dec) {
    if (sec === null || sec === undefined || isNaN(Number(sec))) return "--:--";
    var s = Math.max(0, Number(sec)); dec = dec === undefined ? 1 : dec;
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    var rs = r.toFixed(dec); if (r < 10) rs = "0" + rs;
    if (h > 0) return h + ":" + String(m).padStart(2, "0") + ":" + rs;
    return String(m).padStart(2, "0") + ":" + rs;
  }
  function fmtDurationLong(sec) {
    if (sec === null || sec === undefined || isNaN(Number(sec))) return "—";
    sec = Number(sec);
    if (sec >= 3600) return Math.floor(sec / 3600) + " 小时 " + Math.round((sec % 3600) / 60) + " 分";
    if (sec >= 60) return Math.floor(sec / 60) + " 分 " + Math.round(sec % 60) + " 秒";
    return sec.toFixed(1) + " 秒";
  }
  function niceDate(iso) {
    if (!iso) return "—";
    var d = new Date(iso);
    if (isNaN(d.getTime())) return String(iso);
    function p(n) { return String(n).padStart(2, "0"); }
    return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) + " " + p(d.getHours()) + ":" + p(d.getMinutes());
  }
  function makeBadge(level) {
    var b = el("span", "badge " + (level === "strong" ? "strong" : "review"));
    b.appendChild(el("i", "dot " + (level === "strong" ? "strong" : "review")));
    b.appendChild(document.createTextNode(lev[level] || "待人工复核"));
    return b;
  }
  function placeholder(text) { return el("div", "noimg", text || "预览图不可用"); }

  // ---------- header / hero ----------
  $("generated-pill").textContent = "生成时间 " + niceDate(data.generated_at);
  var ref = run.reference || {};
  $("ref-name").textContent = ref.person_id || "参考人物";
  $("ref-meta").textContent = "有效参考照片 " + (ref.usable_photos || 0) + " 张 · " +
    (ref.aggregation === "mean_l2" ? "均值聚合后 L2 归一化" : (ref.aggregation || "—")) +
    (ref.embedding_dim ? " · " + ref.embedding_dim + " 维归一化特征" : "");
  var engine = run.engine || {};
  $("engine-meta").textContent = (engine.model_name || "—") + " · 推理后端 " +
    ((engine.providers_active && engine.providers_active.length) ? engine.providers_active.join(" / ") : "—") +
    " · 模型加载 " + fmtSec(engine.load_seconds, 2);
  var bd = run.baidu;
  if (bd && bd.remote_dir) {
    var sm = $("source-meta");
    sm.hidden = false;
    sm.textContent = "媒体来源：百度网盘 baidu://" + bd.remote_dir + " · 找到 " + (bd.files_found || 0) +
      " 个（图片 " + (bd.images_found || 0) + " / 视频 " + (bd.videos_found || 0) + "）· 下载成功 " +
      (bd.downloaded || 0) + (bd.download_failed ? " · 失败 " + bd.download_failed : "") +
      " · " + fmtNum((bd.downloaded_bytes || 0) / 1e6, 1) + " MB / " + fmtSec(bd.fetch_seconds, 2) +
      (bd.cache_removed ? " · 临时缓存已清理" : "");
  }
  if (ref.thumbnail) {
    var refImg = el("img");
    refImg.src = asset(ref.thumbnail);
    refImg.alt = "参考人物缩略图";
    refImg.onerror = function () { refImg.remove(); };
    $("avatar").insertBefore(refImg, $("avatar").firstChild);
  } else {
    $("avatar-fallback").textContent = (ref.person_id || "FR").slice(0, 2).toUpperCase();
  }

  var exportOn = !!(run.settings && run.settings.export_clips);
  var tiles = [
    { label: "图片总数", value: stats.total_images || 0, sub: stats.total_images ? "已处理 " + (stats.images_processed || 0) + " · 失败 " + (stats.images_failed || 0) : "未指定图片目录", tone: "accent" },
    { label: "视频总数", value: stats.total_videos || 0, sub: stats.total_videos ? "已处理 " + (stats.videos_processed || 0) + " · 采样 " + (stats.sampled_frames || 0) + " 帧" : "未指定视频目录" },
    { label: "检测到的人脸", value: stats.total_faces_detected || 0, sub: "图片 " + (stats.images_faces_detected || 0) + " · 视频 " + (stats.video_faces_detected || 0) },
    { label: "命中图片", value: stats.hit_images || 0, sub: "高相似 " + (stats.strong_images || 0) + " · 待复核 " + (stats.review_images || 0) },
    { label: "命中视频", value: stats.hit_videos || 0, sub: "共扫描 " + (stats.total_videos || 0) + " 个视频" },
    { label: "候选片段", value: stats.candidate_segments || 0, sub: "高相似 " + (stats.strong_segments || 0) + " · 待复核 " + (stats.review_segments || 0) },
    { label: "已导出片段", value: stats.clips_exported || 0, sub: exportOn ? "自动导出已开启" : "未启用自动导出" },
    { label: "总处理耗时", value: fmtDurationLong(stats.total_processing_seconds), sub: "视频实时倍速 " + (stats.realtime_factor ? fmtNum(stats.realtime_factor, 2) + "x" : "—") }
  ];
  tiles.forEach(function (t) {
    var d = el("div", "stat" + (t.tone ? " " + t.tone : ""));
    d.appendChild(el("div", "label", t.label));
    d.appendChild(el("div", "value", t.value));
    d.appendChild(el("div", "sub", t.sub));
    $("stat-grid").appendChild(d);
  });

  var thr = run.thresholds || {};
  var cand = Number(thr.candidate_threshold), strong = Number(thr.strong_match_threshold);
  var legend = $("legend");
  [["strong", "高相似度候选 ≥ " + fmtNum(strong, 2)], ["review", "待人工复核 " + fmtNum(cand, 2) + " – " + fmtNum(strong, 2) + "，以及单帧命中"], ["none", "未匹配 < " + fmtNum(cand, 2)]].forEach(function (it) {
    var s = el("span", "item"); s.appendChild(el("i", "dot " + it[0])); s.appendChild(document.createTextNode(it[1])); legend.appendChild(s);
  });
  $("threshold-note").textContent = "余弦相似度不是身份确认概率；阈值来源：" + (thr.source === "cli" ? "命令行覆盖" : "config.yaml") + "（实验参数，未经真实标注验证）。";

  // ---------- filtering / sorting ----------
  var state = { filter: "all", sort: "similarity-desc", lightboxItems: [], lightboxIndex: -1 };

  function cmpName(a, b) {
    return String(a).localeCompare(String(b), "zh-Hans-CN", { numeric: true, sensitivity: "base" });
  }
  function passFilter(level) { return state.filter === "all" || state.filter === level; }

  function sortedImages() {
    var arr = images.filter(function (h) { return passFilter(h.level); });
    arr.sort(function (a, b) {
      if (state.sort === "similarity-desc") return (b.similarity - a.similarity) || cmpName(a.file, b.file);
      if (state.sort === "similarity-asc") return (a.similarity - b.similarity) || cmpName(a.file, b.file);
      if (state.sort === "name-asc") return cmpName(a.file, b.file);
      return cmpName(b.file, a.file);
    });
    return arr;
  }
  function segmentList() {
    var list = [];
    videos.forEach(function (v) { (v.segments || []).forEach(function (s) { list.push({ v: v, s: s }); }); });
    return list;
  }
  function sortedVideos() {
    var out = [];
    videos.forEach(function (v) {
      var segs = (v.segments || []).filter(function (s) { return passFilter(s.level); });
      if (!segs.length) return;
      segs = segs.slice();
      if (state.sort === "similarity-desc") segs.sort(function (a, b) { return (b.max_similarity - a.max_similarity) || (a.start_seconds - b.start_seconds); });
      else if (state.sort === "similarity-asc") segs.sort(function (a, b) { return (a.max_similarity - b.max_similarity) || (a.start_seconds - b.start_seconds); });
      else segs.sort(function (a, b) { return a.start_seconds - b.start_seconds; });
      var best = segs.reduce(function (m, s) { return (m === null || s.max_similarity > m.max_similarity) ? s : m; }, null);
      out.push({ video: v, segments: segs, best: best, key: best ? best.max_similarity : 0 });
    });
    out.sort(function (a, b) {
      if (state.sort === "similarity-desc") return (b.key - a.key) || cmpName(a.video.file, b.video.file);
      if (state.sort === "similarity-asc") return (a.key - b.key) || cmpName(a.video.file, b.video.file);
      if (state.sort === "name-asc") return cmpName(a.video.file, b.video.file);
      return cmpName(b.video.file, a.video.file);
    });
    return out;
  }

  function addThumb(box, rel, alt, level, sim) {
    if (rel) {
      var img = el("img"); img.loading = "lazy"; img.decoding = "async"; img.alt = alt || "命中预览";
      img.src = asset(rel);
      img.onerror = function () { img.remove(); box.appendChild(placeholder()); };
      box.appendChild(img);
    } else {
      box.appendChild(placeholder());
    }
    if (level) box.appendChild(makeBadge(level));
    if (sim !== undefined && sim !== null) {
      var chip = el("span", "sim-chip"); chip.appendChild(el("small", null, "余弦相似度")); chip.appendChild(document.createTextNode(fmtNum(sim, 3)));
      box.appendChild(chip);
    }
  }

  // ---------- lightbox ----------
  var lb = $("lightbox"), lbImg = $("lb-img");
  function openLightbox(index) {
    if (index < 0 || index >= state.lightboxItems.length) return;
    state.lightboxIndex = index;
    var it = state.lightboxItems[index];
    lbImg.src = it.src; lbImg.alt = it.title;
    var badge = $("lb-level"); badge.className = "badge " + (it.level === "strong" ? "strong" : "review");
    badge.textContent = lev[it.level] || "";
    $("lb-title").textContent = it.title;
    $("lb-counter").textContent = (index + 1) + " / " + state.lightboxItems.length;
    var meta = $("lb-meta"); meta.textContent = "";
    it.meta.forEach(function (m) { var s = el("span"); s.appendChild(document.createTextNode(m[0] + " ")); s.appendChild(el("b", null, m[1])); meta.appendChild(s); });
    $("lb-prev").disabled = index <= 0; $("lb-next").disabled = index >= state.lightboxItems.length - 1;
    lb.hidden = false; document.body.classList.add("no-scroll");
    $("lb-close").focus();
  }
  function closeLightbox() {
    lb.hidden = true; document.body.classList.remove("no-scroll"); lbImg.removeAttribute("src");
    state.lightboxIndex = -1;
  }
  function stepLightbox(delta) { openLightbox(state.lightboxIndex + delta); }
  $("lb-close").addEventListener("click", closeLightbox);
  $("lb-prev").addEventListener("click", function () { stepLightbox(-1); });
  $("lb-next").addEventListener("click", function () { stepLightbox(1); });
  lb.addEventListener("click", function (e) { if (e.target === lb) closeLightbox(); });
  document.addEventListener("keydown", function (e) {
    if (lb.hidden) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") stepLightbox(-1);
    else if (e.key === "ArrowRight") stepLightbox(1);
  });

  // ---------- render images ----------
  function renderImages() {
    var grid = $("images-grid"); grid.textContent = "";
    var arr = sortedImages();
    grid.hidden = arr.length === 0;
    $("images-empty").hidden = arr.length !== 0;
    if (images.length === 0) {
      $("images-empty-title").textContent = "没有命中图片";
      $("images-empty-text").textContent = (stats.total_images ? "已扫描 " + stats.total_images + " 张图片，没有超过候选阈值的人脸。逐图观察数据已写入 observations.json，可用于离线阈值评估。" : "本次运行没有指定图片目录。");
    } else if (arr.length === 0) {
      $("images-empty-title").textContent = "当前筛选条件下没有图片";
      $("images-empty-text").textContent = "切换到“全部”或“高相似度候选”查看其他结果。";
    }
    $("images-summary").textContent = images.length ? ("共 " + images.length + " 张命中 · 当前显示 " + arr.length + " 张") : "";
    arr.forEach(function (hit) {
      var card = el("article", "card"); card.tabIndex = 0; card.setAttribute("role", "button");
      card.setAttribute("aria-label", "查看大图: " + hit.file);
      var thumb = el("div", "thumb");
      addThumb(thumb, hit.thumbnail || hit.preview, "命中预览: " + hit.file, hit.level, hit.similarity);
      card.appendChild(thumb);
      var body = el("div", "card-body");
      var title = el("h3", "card-title", hit.file); title.title = hit.file; body.appendChild(title);
      var meta = el("div", "card-meta");
      meta.appendChild(el("span", null, "人脸 " + hit.face_width + " × " + hit.face_height + " px"));
      meta.appendChild(el("i", "sep"));
      meta.appendChild(el("span", null, hit.faces_detected + " 张人脸"));
      meta.appendChild(el("i", "sep"));
      meta.appendChild(el("span", null, "相似度 " + fmtNum(hit.similarity, 3)));
      body.appendChild(meta); card.appendChild(body);
      var idx = state.lightboxItems.length;
      state.lightboxItems.push({
        src: asset(hit.preview || hit.thumbnail), title: hit.file, level: hit.level,
        meta: [
          ["余弦相似度", fmtNum(hit.similarity, 3)], ["人脸尺寸", hit.face_width + " × " + hit.face_height + " px"],
          ["画面人脸数", String(hit.faces_detected)], ["分辨率", hit.width + " × " + hit.height],
          ["检测置信度", fmtNum(hit.det_score, 3)], ["清晰度 Laplacian", fmtNum(hit.blur_laplacian, 1)],
          ["耗时", fmtNum(hit.processing_seconds, 2) + " 秒"]
        ]
      });
      card.addEventListener("click", function () { openLightbox(idx); });
      card.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openLightbox(idx); } });
      grid.appendChild(card);
    });
  }

  // ---------- render videos ----------
  function shortClipName(file) { return String(file || "").split("/").pop(); }
  function renderVideos() {
    var grid = $("videos-grid"); grid.textContent = "";
    var list = sortedVideos();
    grid.hidden = list.length === 0;
    $("videos-empty").hidden = list.length !== 0;
    var allSegs = segmentList();
    var shownSegs = list.reduce(function (n, x) { return n + x.segments.length; }, 0);
    if (allSegs.length === 0) {
      $("videos-empty-title").textContent = "没有命中视频片段";
      $("videos-empty-text").textContent = (stats.total_videos ? "已分析 " + stats.total_videos + " 个视频 / " + (stats.sampled_frames || 0) + " 个采样帧，没有达到候选阈值的画面。采样帧观察数据已写入 observations.json。" : "本次运行没有指定视频目录。");
    } else if (list.length === 0) {
      $("videos-empty-title").textContent = "当前筛选条件下没有视频片段";
      $("videos-empty-text").textContent = "切换到“全部”或“高相似度候选”查看其他结果。";
    }
    $("videos-summary").textContent = allSegs.length ? ("共 " + videos.filter(function (v) { return (v.segments || []).length; }).length + " 个命中视频 · " + allSegs.length + " 个片段 · 当前显示 " + shownSegs + " 个") : "";

    list.forEach(function (entry) {
      var v = entry.video, p = v.probe || {}, segs = entry.segments, best = entry.best;
      var card = el("article", "video-card");
      var thumb = el("div", "thumb"); thumb.tabIndex = 0; thumb.setAttribute("role", "button");
      thumb.setAttribute("aria-label", "查看视频最佳帧: " + v.file);
      addThumb(thumb, best.thumbnail || best.screenshot, "最佳匹配帧: " + v.file, best.level, best.max_similarity);
      var thumbIdx = state.lightboxItems.length;
      state.lightboxItems.push({
        src: asset(best.screenshot || best.thumbnail), title: v.file, level: best.level,
        meta: [
          ["出现时间", fmtClock(best.start_seconds) + " – " + fmtClock(best.end_seconds)], ["片段时长", fmtNum(best.duration_seconds, 1) + " 秒"],
          ["最高相似度", fmtNum(best.max_similarity, 3)], ["平均相似度", fmtNum(best.avg_similarity, 3)],
          ["命中帧数", String(best.hit_count)], ["最佳帧时间", fmtClock(best.best.timestamp, 2) + " (" + fmtNum(best.best.timestamp, 2) + "s)"],
          ["人脸尺寸", best.best.face_width + " × " + best.best.face_height + " px"], ["检测置信度", fmtNum(best.best.det_score, 3)],
          ["分辨率", (p.width || "?") + " × " + (p.height || "?")]
        ]
      });
      thumb.addEventListener("click", function () { openLightbox(thumbIdx); });
      thumb.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openLightbox(thumbIdx); } });
      card.appendChild(thumb);

      var head = el("div", "video-head");
      var title = el("h3", "video-title", v.file); title.title = v.file; head.appendChild(title);
      var vmeta = el("div", "video-meta");
      function addVM(t) { if (t) { vmeta.appendChild(el("span", null, t)); } }
      addVM((p.width || "?") + " × " + (p.height || "?"));
      addVM((p.fps ? fmtNum(p.fps, 2) : "?") + " fps");
      addVM((p.codec || "?").toUpperCase());
      addVM(fmtClock(p.duration_seconds, 1) + " 时长");
      addVM(p.audio_present ? "含音频" : "无音频");
      if (p.rotation) addVM("旋转 " + p.rotation + "°");
      if (p.is_vfr) addVM("可变帧率");
      head.appendChild(vmeta); card.appendChild(head);

      var segBox = el("div", "segments");
      var shownClips = {};
      segs.forEach(function (seg) {
        var item = el("div", "segment");
        var top = el("div", "segment-top");
        top.appendChild(el("span", "segment-time", fmtClock(seg.start_seconds) + " – " + fmtClock(seg.end_seconds)));
        top.appendChild(makeBadge(seg.level));
        item.appendChild(top);

        var st = el("div", "segment-stats");
        function stat(label, value) { var s = el("span"); s.appendChild(document.createTextNode(label + " ")); s.appendChild(el("b", null, value)); st.appendChild(s); }
        stat("持续", fmtNum(seg.duration_seconds, 1) + " 秒");
        stat("命中帧", String(seg.hit_count));
        stat("最高相似度", fmtNum(seg.max_similarity, 3));
        stat("平均相似度", fmtNum(seg.avg_similarity, 3));
        stat("最佳帧", fmtClock(seg.best.timestamp, 1));
        stat("人脸", seg.best.face_width + "×" + seg.best.face_height + " px");
        item.appendChild(st);

        if (seg.review_reason === "single_frame_hit") item.appendChild(el("p", "segment-hint", "仅 1 帧命中：不会丢弃，按规则归入待人工复核。"));
        else if (seg.review_reason === "insufficient_hits") item.appendChild(el("p", "segment-hint", "命中帧数少于 minimum_hits：按规则归入待人工复核。"));

        if (seg.clip && seg.clip.file) {
          var f = seg.clip.file;
          if (!shownClips[f]) {
            shownClips[f] = true;
            var wrap = el("div", "clip-wrap");
            var video = el("video"); video.controls = true; video.playsInline = true; video.preload = "metadata";
            video.src = asset(f); if (seg.thumbnail) video.poster = asset(seg.thumbnail);
            wrap.appendChild(video);
            var cap = el("div", "clip-caption");
            cap.appendChild(el("span", null, "已导出片段 · 裁剪区间 " + fmtClock(seg.clip.clip_start_seconds) + " – " + fmtClock(seg.clip.clip_end_seconds) + "（含前后留白）"));
            cap.appendChild(el("code", "mono", shortClipName(f)));
            wrap.appendChild(cap); item.appendChild(wrap);
          } else {
            var shared = el("div", "shared-clip"); shared.appendChild(document.createTextNode("与上方片段合并导出为同一片段")); shared.appendChild(el("code", null, shortClipName(f))); item.appendChild(shared);
          }
        } else if (v.error) {
          item.appendChild(el("div", "clip-missing error", "该视频处理过程中出现异常，未导出片段：" + v.error));
        } else if (v.clip_ranges && v.clip_ranges.length && !exportOn) {
          item.appendChild(el("div", "clip-missing", "未自动导出视频片段（添加 --export-clips 可启用）"));
        } else if (seg.review_reason === "single_frame_hit" && !exportOn) {
          item.appendChild(el("div", "clip-missing", "未自动导出视频片段（添加 --export-clips 可启用）"));
        } else if (seg.asset_error) {
          item.appendChild(el("div", "clip-missing error", "截图/片段导出失败：" + seg.asset_error));
        }
        segBox.appendChild(item);
      });
      card.appendChild(segBox);
      grid.appendChild(card);
    });
  }

  // ---------- insights ----------
  function renderInsights() {
    var buckets = quality.face_size_buckets || [];
    var box = $("buckets"); box.textContent = "";
    buckets.forEach(function (b) {
      var d = el("div", "bucket");
      d.appendChild(el("div", "b-label", b.label));
      d.appendChild(el("div", "b-count", String(b.count)));
      d.appendChild(el("div", "b-ratio", fmtNum((b.ratio || 0) * 100, 1) + "%"));
      box.appendChild(d);
    });
    if (!buckets.length) box.appendChild(el("div", "muted small", "无人脸质量数据"));
    var mini = $("mini-stats"); mini.textContent = "";
    var blur = quality.blur_laplacian || {}, det = quality.det_score || {};
    [["模糊度中位数 (Laplacian)", fmtNum(blur.median, 1)], ["检测置信度中位数", fmtNum(det.median, 3)], ["参与统计人脸数 (含重复帧)", String(quality.total_faces || 0)]].forEach(function (it) {
      var d = el("div", "mini"); d.appendChild(el("div", "m-label", it[0])); d.appendChild(el("div", "m-val", it[1])); mini.appendChild(d);
    });

    var rows = [
      ["模型加载", fmtSec(perf.model_load_seconds, 2)],
      ["平均图片处理", perf.image_avg_processing_seconds === null || perf.image_avg_processing_seconds === undefined ? "—" : fmtNum(perf.image_avg_processing_seconds, 3) + " 秒/张"],
      ["图片处理速度", perf.images_per_second ? fmtNum(perf.images_per_second, 2) + " 张/秒" : "—"],
      ["视频处理倍速", perf.video_realtime_factor ? fmtNum(perf.video_realtime_factor, 2) + "x 实时" : "—"],
      ["视频解码等待", perf.decode_wait_seconds !== null && perf.decode_wait_seconds !== undefined ? fmtNum(perf.decode_wait_seconds, 2) + " 秒" : "—"],
      ["人脸检测耗时", perf.detect_seconds !== null && perf.detect_seconds !== undefined ? fmtNum(perf.detect_seconds, 2) + " 秒" : "—"],
      ["特征提取耗时", perf.extract_seconds !== null && perf.extract_seconds !== undefined ? fmtNum(perf.extract_seconds, 2) + " 秒" : "—"],
      ["特征匹配耗时", perf.match_seconds !== null && perf.match_seconds !== undefined ? fmtNum(perf.match_seconds, 3) + " 秒" : "—"],
      ["峰值内存", perf.peak_memory_mb ? fmtNum(perf.peak_memory_mb, 0) + " MB" : "—"],
      ["已处理视频时长", perf.video_seconds_processed ? fmtClock(perf.video_seconds_processed, 1) : "—"]
    ];
    var dl = $("perf-list"); dl.textContent = "";
    rows.forEach(function (r) { var row = el("div", "perf-row"); row.appendChild(el("dt", null, r[0])); row.appendChild(el("dd", null, r[1])); dl.appendChild(row); });
    $("perf-sub").textContent = "本次实际运行测量值（非目标值）；解码等待与 AI 推理在管道中部分重叠，并非独立解码耗时。";
    $("footer-engine").textContent = "引擎：" + (engine.model_name || "—") + " · " + (engine.model_key || "—") + " · 生成于 " + (data.generated_at || "—");
  }

  function renderErrors() {
    var errs = data.errors || []; var panel = $("errors-panel");
    if (!errs.length) { panel.hidden = true; return; }
    panel.hidden = false; $("errors-count").textContent = "(" + errs.length + " 项，单文件失败未中断任务)";
    var ul = $("errors-list"); ul.textContent = "";
    errs.forEach(function (e) {
      var li = el("li"); li.appendChild(el("code", null, (e.media_type || "item") + " · " + (e.file || "—") + (e.stage ? " [" + e.stage + "]" : "")));
      li.appendChild(document.createTextNode(" — " + (e.error || "")));
      ul.appendChild(li);
    });
  }

  // ---------- counts + render all ----------
  function updateCounts() {
    var segs = segmentList();
    var all = images.length + segs.length;
    var strong = images.filter(function (h) { return h.level === "strong"; }).length + segs.filter(function (x) { return x.s.level === "strong"; }).length;
    $("count-all").textContent = all; $("count-strong").textContent = strong; $("count-review").textContent = all - strong;
  }
  function renderAll() {
    state.lightboxItems = [];
    renderImages();
    renderVideos();
    updateCounts();
  }

  document.querySelectorAll(".segmented button").forEach(function (btn) {
    btn.addEventListener("click", function () {
      state.filter = btn.getAttribute("data-filter");
      document.querySelectorAll(".segmented button").forEach(function (b) {
        var on = b === btn; b.classList.toggle("active", on); b.setAttribute("aria-pressed", on ? "true" : "false");
      });
      renderAll();
    });
  });
  $("sort-select").addEventListener("change", function (e) { state.sort = e.target.value; renderAll(); });

  renderInsights();
  renderErrors();
  renderAll();
})();
</script>
</body>
</html>
'''
