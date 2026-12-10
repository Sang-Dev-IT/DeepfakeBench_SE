// Shared helpers: page text, DOM builder, API access, number tweening, page header.

const TEXT = {
  'nav.training': 'Huấn luyện',
  'nav.results': 'Kết quả',
  'nav.demo': 'Demo',
  'nav.game': 'Người và máy',
  'run.label': 'Run',
  'status.connecting': 'Đang kết nối',
  'status.live': 'Trực tiếp',
  'status.replay': 'Đang phát lại',
  'status.paused': 'Tạm dừng',
  'status.finished': 'Đã hoàn tất',
  'status.stale': 'Đã dừng',
  'status.waiting': 'Chờ dữ liệu mới',
  'chart.metricSmooth': 'Chỉ số huấn luyện (trung bình trượt)',
  'series.raw': 'từng batch',
  'series.trend': 'xu hướng',
  'status.done': 'Hết bản ghi',
  'status.failed': 'Dừng do lỗi',
  'status.offline': 'Mất kết nối, đang thử lại',
  'banner.sample': 'Run này được tạo tổng hợp để minh họa giao diện, các con số không phải kết quả benchmark thật.',
  'banner.sampleTitle': 'Dữ liệu mẫu.',
  'mode.live': 'Trực tiếp',
  'mode.replay': 'Phát lại',
  'btn.play': 'Phát',
  'btn.pause': 'Tạm dừng',
  'btn.restart': 'Từ đầu',
  'btn.again': 'Phát lại',
  'speed.label': 'Tốc độ',
  'readout.step': 'Bước',
  'readout.lr': 'Learning rate',
  'readout.loss': 'Loss',
  'metric.acc': 'Độ chính xác',
  'metric.auc': 'AUC',
  'chart.loss': 'Hàm mất mát',
  'chart.metric': 'Chỉ số huấn luyện',
  'chart.step': 'bước',
  'epoch.of': 'Epoch {n}/{total}',
  'epoch.unknown': 'Epoch {n}',
  'eval.title': 'Lần đánh giá gần nhất',
  'eval.none': 'Chưa có lần đánh giá nào',
  'eval.at': 'tại bước {step}',
  'strip.epoch': 'Epoch',
  'strip.elapsed': 'Thời gian chạy',
  'strip.eta': 'Còn khoảng',
  'strip.rate': 'Tốc độ',
  'strip.step': 'Bước',
  'strip.stall': '{d} chưa có số mới, máy có thể đang treo',
  'alert.failed': 'Dừng do lỗi sau bước {step}.',
  'alert.gap': 'Trước đó {d} không có số mới.',
  'alert.gapOnly': 'Không có số mới trong {d} trước khi dừng.',
  'alert.details': 'Xem lỗi gốc',
  'zone.run': 'Lượt huấn luyện',
  'dur.perStep': '{n} giây/bước',
  'zone.forge': 'Bốn thành phần loss của UCF',
  'zone.forgeLead': 'Loss tổng là tổng có trọng số của bốn thành phần. Ống càng to, thành phần đó chiếm càng nhiều trong loss tổng.',
  'zone.loss': 'Diễn biến loss',
  'zone.lossLead': 'Đường mờ là loss của từng batch, đường đậm là xu hướng sau khi làm mượt.',
  'zone.eval': 'Kết quả đánh giá',
  'zone.evalLead': 'Đường liền là độ chính xác và AUC trên batch huấn luyện, đã làm mượt. Chấm trắng là AUC trên tập kiểm tra ở từng lần đánh giá.',
  'eval.best': 'AUC cao nhất {auc}, tại bước {step}',
  'epoch.short': 'Epoch {n}',
  'dur.s': '{n} giây',
  'dur.m': '{n} phút',
  'dur.h': '{h} giờ',
  'dur.hm': '{h} giờ {m} phút',
  'forge.aria': 'Hình 3D: ảnh đi qua hai nhánh rồi tách thành bốn thành phần của loss',
  'forge.drag': 'Kéo ngang để xoay hình',
  'forge.wait': 'Chưa có số liệu',
  'forge.sum': 'Tổng bốn thành phần: {sum}, bằng loss tổng tại bước {step}.',
  'forge.mismatch': 'Tổng bốn thành phần ({sum}) khác loss tổng ({overall}), nên không chia tỉ lệ.',
  'forge.input': 'Ảnh vào',
  'forge.towerA': 'Tìm dấu vết giả',
  'forge.towerB': 'Giữ nội dung ảnh',
  'news.title': 'Thay đổi so với bước đầu',
  'news.basis': 'giá trị hiện tại lấy theo đường xu hướng',
  'news.top': '{name} chiếm phần lớn nhất trong loss: {pct}',
  'news.down': '{name} giảm từ {from} xuống {to}',
  'news.up': '{name} tăng từ {from} lên {to}',
  'news.total': 'Loss tổng',
  'timeline.label': 'Tua đến bước',
  'timeline.hint': 'Kéo để xem lại từ một bước bất kỳ',
  'timeline.liveOnly': 'Không tua được khi đang chạy trực tiếp',
  'empty.title': 'Chưa có run nào để hiển thị',
  'empty.body': 'Chạy huấn luyện với dashboard_every lớn hơn 0, hoặc tạo run mẫu bằng lệnh:',
  'empty.cmd': 'python dashboard/tools/make_fixture.py',
  'error.load': 'Không tải được dữ liệu: {msg}',
  'results.title': 'Kết quả trên tập kiểm tra',
  'results.run': 'Lượt chạy',
  'results.model': 'Model',
  'results.dataset': 'Bộ dữ liệu',
  'results.sample': 'mẫu',
  'results.none': 'Chưa có kết quả đánh giá nào. Run cần ít nhất một lần test.',
  'results.pick': 'Lượt chạy',
  'results.optSmall': '{n} ảnh kiểm tra',
  'results.state.live': 'Đang huấn luyện',
  'results.point.best': 'Lần kiểm tra tốt nhất',
  'results.point.latest': 'Lần kiểm tra mới nhất',
  'results.points': 'Lần kiểm tra',
  'results.hint.auc': 'Khả năng tách ảnh thật và ảnh giả',
  'results.hint.acc': 'Tỉ lệ ảnh đoán đúng',
  'results.hint.ap': 'Độ chính xác khi báo ảnh giả',
  'results.hint.eer': 'Tỉ lệ nhầm, càng thấp càng tốt',
  'results.hint.accReal': 'Ảnh thật được nhận đúng là thật',
  'results.hint.accFake': 'Ảnh giả được nhận đúng là giả',
  'results.hint.line': 'Đường: giá trị qua từng lần kiểm tra. Chấm: lần đang xem.',
  'results.metrics': 'Chỉ số',
  'results.over': '{name} qua từng lần kiểm tra',
  'results.matrix': 'Ma trận nhầm lẫn',
  'results.hint.matrix': 'Phần màu vàng là số ảnh bị nhầm.',
  'results.byClass.real': '{n} ảnh thật',
  'results.byClass.fake': '{n} ảnh giả',
  'results.byClass.right': '{n} đúng',
  'results.byClass.asFake': '{n} bị cho là giả',
  'results.byClass.asReal': '{n} bị cho là thật',
  'results.roc': 'Đường ROC',
  'results.rocAxes': 'Trục ngang: tỉ lệ báo nhầm ảnh thật (FPR). Trục dọc: tỉ lệ bắt đúng ảnh giả (TPR).',
  'results.samples': 'Ảnh mẫu',
  'results.eer': 'EER',
  'results.ap': 'AP',
  'results.acc': 'Accuracy',
  'results.accReal': 'Đúng trên ảnh thật',
  'results.accFake': 'Đúng trên ảnh giả',
  'filter.all': 'Tất cả',
  'filter.correct': 'Đoán đúng',
  'filter.wrong': 'Đoán sai',
  'filter.real': 'Ảnh thật',
  'filter.fake': 'Ảnh giả',
  'sample.real': 'thật',
  'sample.fake': 'giả',
  'sample.pFake': 'xác suất giả {p}',
  'sample.noImage': 'Ảnh không có trên máy này',
  'sample.none': 'Chưa có ảnh mẫu cho dataset này.',
  'chance': 'Đoán ngẫu nhiên',
  'nav.workflow': 'Quy trình',
  'nav.about': 'Giới thiệu',
  'demo.stress.title': 'Thử làm khó máy',
  'demo.stress.titleBy': 'Thử làm khó {model}',
  'demo.stress.hint': 'Làm xấu ảnh dần và chấm lại từng mức. Cột càng cao càng nghiêng về "giả".',
  'demo.stress.blur': 'Làm mờ',
  'demo.stress.jpeg': 'Nén JPEG',
  'demo.stress.shrink': 'Thu nhỏ',
  'demo.stress.run': 'Chạy thử',
  'demo.stress.running': 'Đang thử mức {i}/{n}',
  'demo.stress.flip': 'Máy đổi ý ở mức {level}: từ "{from}" sang "{to}".',
  'demo.stress.hold': 'Máy giữ nguyên kết luận "{label}" ở mọi mức.',
  'game.how1': 'Mỗi ảnh chỉ có hai lựa chọn: thật hoặc giả (phím R hoặc F).',
  'game.how2': 'Sau khi chọn, máy hiện đáp án và vùng chú ý.',
  'game.how3': 'Cuối cùng so điểm của bạn với máy.',
  'game.noLive': 'Máy chủ suy luận chưa chạy: kết quả của máy lấy từ lượt test đã lưu, và sẽ không có bản đồ nhiệt.',
  'game.start': 'Bắt đầu',
  'game.imageAlt': 'Ảnh khuôn mặt số {n}',
  'game.round': 'Ảnh {n} / {total}',
  'game.you': 'Bạn',
  'game.machine': 'Máy',
  'game.question': 'Ảnh này thật hay giả?',
  'game.looking': 'Máy đang nhìn ảnh',
  'game.answer': 'Đáp án: ảnh {label}',
  'game.right': 'đúng',
  'game.wrong': 'sai',
  'game.pFake': 'khả năng giả',
  'game.looked': 'Máy chú ý nhiều nhất ở {where}.',
  'game.stored': 'Kết quả của máy lấy từ lượt test đã lưu.',
  'game.next': 'Ảnh tiếp theo',
  'game.finish': 'Xem kết quả',
  'game.win': 'Bạn thắng máy!',
  'game.lose': 'Máy thắng lần này.',
  'game.draw': 'Hòa.',
  'game.breakdown': 'Cả hai cùng đúng: {both}. Chỉ bạn đúng: {you}. Chỉ máy đúng: {machine}.',
  'game.testNote': 'Trên toàn bộ {n} ảnh test của run này, máy đạt {acc}.',
  'game.pickNote': 'Ảnh lấy từ các ca máy chắc chắn nhất, cả đúng lẫn sai, nên điểm này không phải độ chính xác thật.',
  'game.again': 'Chơi lại',
  'demo.layers': 'Lớp hiển thị',
  'demo.heat': 'Bản đồ nhiệt',
  'demo.boxes': 'Khoanh vùng',
  'demo.evidence.fake': 'Vùng khiến {model} nghi là giả',
  'demo.evidence.real': 'Vùng khiến {model} tin là thật',
  'demo.region': 'Vùng {n}',
  'demo.regionAt': '{where}, giữ {pct} bằng chứng',
  'demo.noRegions': 'Không có vùng nào nổi bật: bằng chứng trải đều trên toàn ảnh.',
  'demo.legend.fake': 'đỏ: hướng về "giả"',
  'demo.legend.real': 'xanh: hướng về "thật"',
  'demo.caveat': 'Đây là nơi model chú ý, không phải vùng đã bị sửa.',
  'pos.top-left': 'góc trên bên trái', 'pos.top': 'phía trên', 'pos.top-right': 'góc trên bên phải',
  'pos.left': 'bên trái', 'pos.center': 'ở giữa', 'pos.right': 'bên phải',
  'pos.bottom-left': 'góc dưới bên trái', 'pos.bottom': 'phía dưới', 'pos.bottom-right': 'góc dưới bên phải',
  'demo.drop': 'Kéo ảnh khuôn mặt vào đây',
  'demo.dropTypes': 'JPEG, PNG hoặc WebP, tối đa 5 MB',
  'demo.dropNow': 'Thả ảnh để kiểm tra',
  'demo.scanning': 'Đang quét',
  'demo.elapsed': '{ms} ms',
  'demo.boundary': 'ranh giới 50%',
  'demo.heroBy': 'khả năng là ảnh giả, theo {model}',
  'demo.heroOne': 'khả năng là ảnh giả',
  'demo.hit.right': 'Đoán đúng',
  'demo.hit.wrong': 'Đoán sai',
  'demo.agree': 'Cả {n} model cùng kết luận.',
  'demo.disagree': 'Không thống nhất',
  'demo.disagreeBody': 'Các model cho kết luận khác nhau. Xem từng model bên dưới.',
  'demo.mark.right': 'đúng',
  'demo.mark.wrong': 'sai',
  'demo.rowSay': '{model}: {verdict}, {pct} khả năng là ảnh giả.',
  'demo.liveMeta': '{s} giây trên {device}',
  'demo.storedMeta': 'tính sẵn lúc test',
  'demo.pick': 'Chọn ảnh',
  'demo.empty': 'Chọn một ảnh bên dưới, hoặc đưa ảnh của bạn vào khung.',
  'demo.analyzing': 'Đang phân tích',
  'demo.verdict.fake': 'Giả',
  'demo.verdict.real': 'Thật',
  'demo.pFake': 'Khả năng là ảnh giả',
  'demo.live': 'Chấm trực tiếp, {ms} ms trên {device}',
  'demo.stored': 'Kết quả tính sẵn lúc test, không chạy lại',
  'demo.runLive': 'Chấm trực tiếp ảnh này',
  'demo.truth': 'Nhãn đúng là {label}.',
  'demo.correct': 'Model đoán đúng.',
  'demo.wrong': 'Model đoán sai.',
  'demo.down.title': 'Máy chủ suy luận chưa chạy.',
  'demo.down.body': 'Vẫn xem được kết quả tính sẵn của các ảnh bên dưới. Để chấm ảnh mới, chạy',
  'demo.cmd': 'python dashboard/sidecar/server.py',
  'demo.retry': 'Kiểm tra lại',
  'demo.model': '{model} từ run {run}',
  'demo.testAuc': 'AUC {auc} trên {dataset}',
  'demo.faceNote': 'Model học trên ảnh khuôn mặt đã cắt sát. Với loại ảnh khác, điểm số kém tin cậy.',
  'demo.gallery': 'Ảnh từ lượt test trên {dataset}',
  'demo.badType': 'Chỉ nhận ảnh JPEG, PNG hoặc WebP, tối đa 5 MB.',
  // page heads: a 2-7 word noun phrase, then one neutral lead sentence
  'page.about.title': 'Kiến trúc mô hình UCF',
  'page.about.lead': 'UCF tách dấu vết giả thành phần chung và phần riêng, rồi chỉ dùng phần chung để chấm ảnh.',
  'page.workflow.title':'Quy trình phát hiện ảnh giả',
  'page.workflow.lead': 'Bốn chặng, từ dữ liệu tới một ảnh mới được chấm thật hay giả.',
  'page.training.title': 'Quá trình huấn luyện',
  'page.training.lead': 'Số liệu đọc từ log của từng lượt chạy. Lượt đang chạy tự cập nhật.',
  'page.results.title': 'Kết quả trên tập kiểm tra',
  'page.results.lead': 'Chọn một lượt chạy, rồi chọn một chỉ số để xem diễn biến qua từng lần kiểm tra.',
  'page.demo.title': 'Kiểm tra một ảnh khuôn mặt',
  'page.demo.lead': 'Chọn ảnh mẫu hoặc tải ảnh lên. Model cho biết khả năng ảnh là giả.',
  'page.game.title': 'Người và máy đoán ảnh giả',
  'page.game.lead': '{n} ảnh khuôn mặt. Bạn đoán trước, rồi xem máy đoán gì và máy nhìn vào đâu.',
  'live.chip': '{model} đang huấn luyện',
  'live.title': 'Lượt {run} đang chạy, bấm để xem',
  'foot.team': 'Nhóm 06, Trường ĐH CNTT',
};

export const t = (key, vars = {}) =>
  String(TEXT[key] ?? key).replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? '');

/** DOM builder. Text goes in as text nodes, never as HTML, because run and dataset names come from disk. */
export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value == null || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? '' : value);
  }
  for (const child of children.flat()) {
    node.append(child instanceof Node ? child : document.createTextNode(String(child ?? '')));
  }
  return node;
}

export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

export async function api(path) {
  const res = await fetch(path, { headers: { Accept: 'application/json' } });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${res.status}`);
  }
  return res.json();
}

export const query = () => new URLSearchParams(location.search);

export function setQuery(params) {
  const q = query();
  for (const [k, v] of Object.entries(params)) (v == null ? q.delete(k) : q.set(k, v));
  history.replaceState(null, '', `${location.pathname}?${q}`);
}

// Vietnamese number style everywhere on screen: 1.920 and 0,983.
const formats = new Map();
const viFormat = (digits) => {
  if (!formats.has(digits)) {
    formats.set(digits, new Intl.NumberFormat('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits }));
  }
  return formats.get(digits);
};
/** A finite number with a fixed count of decimals, written the Vietnamese way. Use this instead of toFixed for text. */
export const dec = (v, digits = 0) => viFormat(digits).format(v).replace('-', '−');
export const num = (v, digits = 3) => (v == null || !Number.isFinite(v) ? '—' : dec(v, digits));
export const pct = (v, digits = 1) => (v == null || !Number.isFinite(v) ? '—' : `${dec(v * 100, digits)}%`);
export const int = (v) => (v == null || !Number.isFinite(v) ? '—' : dec(Math.round(v)));
export const sci = (v) => (v == null ? '—' : v >= 0.001 ? dec(v, 4) : v.toExponential(1).replace('.', ','));

/** Animate a number inside `node`. Jumps straight to the value under reduced motion. */
export function tween(node, to, format = num, duration = 450) {
  if (to == null || !Number.isFinite(to)) { node.textContent = '—'; node._v = null; return; }
  cancelAnimationFrame(node._raf);
  const from = node._v ?? to;
  node._v = to;
  if (reducedMotion || from === to) { node.textContent = format(to); return; }
  const start = performance.now();
  const frame = (now) => {
    const k = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - k, 3);
    node.textContent = format(from + (to - from) * eased);
    if (k < 1) node._raf = requestAnimationFrame(frame);
  };
  node._raf = requestAnimationFrame(frame);
}

const PAGES = [
  ['about', 'about.html', 'nav.about'],
  ['workflow', 'workflow.html', 'nav.workflow'],
  ['training', 'index.html', 'nav.training'],
  ['results', 'results.html', 'nav.results'],
  ['demo', 'demo.html', 'nav.demo'],
];

// A face in a detector frame: the real half is a solid line, the generated half breaks into dashes.
const LOGO = `<svg viewBox="0 0 32 32" aria-hidden="true">
  <path class="frame" d="M2 9V4a2 2 0 0 1 2-2h5M23 2h5a2 2 0 0 1 2 2v5M30 23v5a2 2 0 0 1-2 2h-5M9 30H4a2 2 0 0 1-2-2v-5"/>
  <path class="real" d="M16 7c-5 0-8 3.5-8 8.5s4 9.5 8 9.5"/>
  <path class="fake" d="M16 7c5 0 8 3.5 8 8.5s-4 9.5-8 9.5"/>
  <circle class="real-eye" cx="12.6" cy="15" r="1.6"/>
  <circle class="fake-eye" cx="19.4" cy="15" r="1.6"/>
  <path class="logo-scan" d="M5 6h22"/>
</svg>`;

// One line icon per page, drawn on a 20x20 grid with the current text color.
const TAB_ICONS = {
  about: '<circle cx="10" cy="10" r="7.5"/><path d="M10 9v5"/><circle cx="10" cy="6.3" r="0.4"/>',
  workflow: '<circle cx="4.5" cy="10" r="2"/><circle cx="15.5" cy="4.5" r="2"/><circle cx="15.5" cy="15.5" r="2"/><path d="M6.4 9.1l7.2-3.7M6.4 10.9l7.2 3.7"/>',
  training: '<path d="M3 3v14h14"/><path d="M5.5 5.5c1.4 4 3 6.2 5.4 7.4 1.6.8 3.4 1 5.6 1"/>',
  results: '<path d="M4.5 16.5v-5M10 16.5v-11M15.5 16.5v-8"/>',
  demo: '<path d="M3 7V4.2C3 3.5 3.5 3 4.2 3H7M13 3h2.8c.7 0 1.2.5 1.2 1.2V7M17 13v2.8c0 .7-.5 1.2-1.2 1.2H13M7 17H4.2c-.7 0-1.2-.5-1.2-1.2V13"/><circle cx="10" cy="10" r="3"/>',
  game: '<circle cx="5.5" cy="7" r="2.2"/><path d="M2 15.5c.5-2.5 1.9-3.8 3.5-3.8s3 1.3 3.5 3.8"/><rect x="12" y="5.5" width="6" height="9" rx="1.4"/><path d="M14 9h2M14 11.5h2"/>',
};

function tabIcon(id) {
  const icon = h('span', { class: 'tab-icon', 'aria-hidden': 'true' });
  icon.innerHTML = `<svg viewBox="0 0 20 20">${TAB_ICONS[id]}</svg>`; // constant markup, no data goes into it
  return icon;
}

/** The rule under the open tab slides over from the page you came from, then stays put. */
function slideLine(nav, line, links, active) {
  const current = links.find((a) => a.dataset.page === active);
  if (!current) return;
  const moveTo = (a) => {
    const label = a.querySelector('.tab-label');
    line.style.width = `${label.offsetWidth}px`;
    line.style.transform = `translateX(${label.offsetLeft}px)`; // the label's offset parent is the nav itself
  };
  const from = links.find((a) => a.dataset.page === sessionStorage.getItem('page'));
  sessionStorage.setItem('page', active);

  nav.scrollLeft = current.offsetLeft - (nav.clientWidth - current.offsetWidth) / 2;
  moveTo(from && from.querySelector('.tab-label').offsetWidth ? from : current);
  line.getBoundingClientRect(); // commit the start position before the transition is switched on
  line.classList.add('ready');
  requestAnimationFrame(() => requestAnimationFrame(() => moveTo(current)));
  addEventListener('resize', () => moveTo(current));
}

export const MODEL_NAMES = { ucf: 'UCF', ucf_celebdf: 'UCF Celeb-DF', xception: 'Xception', effort: 'Effort' };
export const modelName = (m) => (m ? MODEL_NAMES[m.toLowerCase()] ?? m : null);

const LIVE_POLL_MS = 30000;

/** Title and lead of the page, above the page's own content (pages rebuild #main, so it sits outside it). */
function mountPageHead(active, vars) {
  const main = document.getElementById('main');
  if (!main || !TEXT[`page.${active}.title`]) return;
  main.before(h('header', { class: 'page-head' },
    h('h1', {}, t(`page.${active}.title`, vars)),
    h('p', { class: 'lead' }, t(`page.${active}.lead`, vars))));
}

/** Footer: the logo on the left, the team on the right. */
function mountFooter() {
  const logo = h('span', { class: 'logo' });
  logo.innerHTML = LOGO; // constant markup above, no data goes into it
  document.body.append(h('footer', { class: 'site-foot' },
    h('div', { class: 'foot-inner' },
      h('a', { class: 'brand', href: 'about.html' }, logo, h('span', {}, 'DeepfakeBench')),
      h('span', { class: 'foot-team' }, t('foot.team')))));
}

/** A pulsing chip in the header while a run is training; it links to that run. */
function liveChip() {
  const text = h('span', { class: 'live-text' });
  const chip = h('a', { class: 'live-chip', hidden: true }, h('i', { 'aria-hidden': 'true' }), text);
  const show = (runs) => {
    const run = runs.find((r) => r.status === 'live' && !r.synthetic);
    chip.hidden = !run;
    if (!run) return;
    chip.href = `index.html?run=${encodeURIComponent(run.id)}`;
    chip.title = t('live.title', { run: run.id });
    text.textContent = t('live.chip', { model: modelName(run.model) });
  };
  return { chip, show };
}

/** Sticky one-line header (logo, page links, live run), the page's title, and the footer. */
export function mountHeader(active, vars = {}) {
  const links = PAGES.map(([id, href, label]) =>
    h('a', { href, 'data-page': id, title: t(label), 'aria-current': active === id ? 'page' : null },
      tabIcon(id), h('span', { class: 'tab-label' }, t(label))));
  const line = h('i', { class: 'nav-line', 'aria-hidden': 'true' });
  const nav = h('nav', { class: 'tabs', 'aria-label': 'Các trang' }, links, line);
  const logo = h('span', { class: 'logo' });
  logo.innerHTML = LOGO; // constant markup above, no data goes into it
  const live = liveChip();
  const bar = h('header', { class: 'bar' },
    h('div', { class: 'bar-inner' },
      h('a', { class: 'brand', href: 'about.html' }, logo, h('span', { class: 'brand-name' }, 'DeepfakeBench')),
      nav, live.chip));
  document.body.prepend(bar);
  slideLine(nav, line, links, active);
  mountPageHead(active, vars);
  mountFooter();

  // A failed poll leaves the last state on screen.
  const poll = () => api('/api/runs').then((runs) => live.show(runs)).catch(() => {});
  poll();
  setInterval(poll, LIVE_POLL_MS);

  const onScroll = () => bar.classList.toggle('is-scrolled', scrollY > 4);
  addEventListener('scroll', onScroll, { passive: true });
  onScroll();
  return bar;
}

export function sampleBanner() {
  return h('p', { class: 'banner-sample', role: 'note' }, h('strong', {}, t('banner.sampleTitle')), ' ', t('banner.sample'));
}

export function emptyState(container) {
  container.replaceChildren(h('section', { class: 'empty' },
    h('h2', {}, t('empty.title')),
    h('p', { class: 'muted' }, t('empty.body')),
    h('p', {}, h('code', {}, t('empty.cmd')))));
}

/** Pick the run to show: ?run= if valid, else a live one, else the most recent. */
export function pickRun(runs, wanted, { needResults = false } = {}) {
  const pool = needResults ? runs.filter((r) => r.has_results) : runs;
  return pool.find((r) => r.id === wanted) || pool.find((r) => r.status === 'live') || pool[0] || null;
}
