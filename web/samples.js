(() => {
  const liveSamples = [
    {label:'Giraffe Cam', case:'Zoos Victoria · Hươu cao cổ', poster:'/samples/giraffes.jpg', url:'https://www.youtube.com/watch?v=hNexlUkTTuc', source:'https://commons.wikimedia.org/wiki/File:Savannah_giraffes.jpg', author:'Alex shema', license:'CC BY-SA 4.0'},
    {label:'Lion Cam', case:'Zoos Victoria · Sư tử', poster:'/samples/lion.jpg', url:'https://www.youtube.com/watch?v=gTz_7tKUfYM', source:'https://commons.wikimedia.org/wiki/File:Lion_portrait.jpg', author:'GollyGforce', license:'CC BY 2.0'},
    {label:'Penguin Cam', case:'Zoos Victoria · Chim cánh cụt', poster:'/samples/penguin.jpg', url:'https://www.youtube.com/watch?v=3CAU9Ex_GKk', source:'https://commons.wikimedia.org/wiki/File:African_penguin,_Cape_Town_(_1050598).jpg', author:'Matti Blume', license:'CC BY-SA 4.0'},
    {label:'Snow Leopard Cam', case:'Zoos Victoria · Ngoài tập lớp', poster:'/samples/leopard.jpg', url:'https://www.youtube.com/watch?v=4wb6o3QvrxY', source:'https://commons.wikimedia.org/wiki/File:Leopard_Tree_AdF.jpg', author:'Arturo de Frias Marques', license:'CC BY-SA 4.0'},
    {label:'Tembe Elephant Park', case:'Africam · Voi và thú hoang dã', poster:'/samples/elephant.jpg', url:'https://www.youtube.com/watch?v=gdrNUUf-cQw', source:'https://commons.wikimedia.org/wiki/File:African_bush_elephants_(Loxodonta_africana)_female_with_six-week-old_baby.jpg', author:'Charles J. Sharp', license:'CC BY-SA 4.0'},
    {label:'Nkorho Bush Lodge', case:'Africam · Vũng nước', poster:'/samples/elephant-zebra.jpg', url:'https://www.youtube.com/watch?v=sQAhSkjRKGk', source:'https://commons.wikimedia.org/wiki/File:Elephant_and_Zebra_in_Hwange.jpg', author:'Faypearse', license:'CC BY-SA 4.0'},
    {label:'Mara River', case:'Africam · Động vật di cư', poster:'/samples/landscape.jpg', url:'https://www.youtube.com/watch?v=ACc7IkdOF-Y', source:'https://commons.wikimedia.org/wiki/File:Savanna_landscape_at_Sabi_Sand.jpg', author:'Cosal', license:'CC BY-SA 4.0'},
    {label:'Wild Africa Live', case:'Africam · Nhiều camera safari', poster:'/samples/giraffes.jpg', url:'https://www.youtube.com/watch?v=qpukdDslCjk', source:'https://commons.wikimedia.org/wiki/File:Savannah_giraffes.jpg', author:'Alex shema', license:'CC BY-SA 4.0'},
    {label:'Senyati Waterhole', case:'Africam · Voi và thú hoang dã', poster:'/samples/elephant.jpg', url:'https://www.youtube.com/watch?v=EdDdTrahHjI', source:'https://commons.wikimedia.org/wiki/File:African_bush_elephants_(Loxodonta_africana)_female_with_six-week-old_baby.jpg', author:'Charles J. Sharp', license:'CC BY-SA 4.0'}
  ];
  let loading = false;

  // Tạo khu vực chọn các mẫu ảnh video hoặc stream.
  function makePanel(target, title, subtitle, live = false) {
    const panel = document.createElement('section');
    panel.className = `card sample-panel${live ? ' sample-live' : ''}`;
    panel.setAttribute('aria-label', title);
    const heading = document.createElement('div'); heading.className = 'sample-heading';
    const copy = document.createElement('div');
    const name = document.createElement('div'); name.className = 'section-title'; name.textContent = title;
    const sub = document.createElement('div'); sub.className = 'section-sub'; sub.textContent = subtitle;
    copy.append(name, sub);
    const actions = document.createElement('div'); actions.className = 'sample-heading-actions';
    const count = document.createElement('span'); count.className = 'sample-count';
    const prev = document.createElement('button'); prev.type = 'button'; prev.className = 'sample-scroll'; prev.setAttribute('aria-label','Xem mẫu trước'); prev.textContent = '←';
    const next = document.createElement('button'); next.type = 'button'; next.className = 'sample-scroll'; next.setAttribute('aria-label','Xem mẫu tiếp'); next.textContent = '→';
    actions.append(count,prev,next); heading.append(copy, actions);
    const list = document.createElement('div'); list.className = 'sample-list';
    list.tabIndex = 0; list.setAttribute('aria-label', `${title} · cuộn ngang`);
    prev.addEventListener('click',()=>list.scrollBy({left:-330,behavior:'smooth'}));
    next.addEventListener('click',()=>list.scrollBy({left:330,behavior:'smooth'}));
    panel.append(heading, list);
    target.insertAdjacentElement('afterend', panel);
    return {list, count};
  }

  // Tạo thẻ mẫu có ảnh minh họa và thông tin nguồn.
  function makeCard(item, action, live = false) {
    const card = document.createElement('div'); card.className = 'sample-card';
    const button = document.createElement('button'); button.type = 'button'; button.className = 'sample-button';
    button.setAttribute('aria-label', `${live ? 'Mở livestream' : 'Phân tích mẫu'} ${item.label}`);
    const imageWrap = document.createElement('div'); imageWrap.className = 'sample-image-wrap';
    const img = document.createElement('img'); img.src = item.poster; img.alt = ''; img.loading = 'lazy';
    const kind = document.createElement('span'); kind.className = 'sample-kind';
    kind.textContent = live ? 'LIVE' : item.type === 'video' ? '▶ 6 giây' : item.case;
    imageWrap.append(img, kind);
    const copy = document.createElement('div'); copy.className = 'sample-copy';
    const label = document.createElement('strong'); label.textContent = item.label;
    const details = document.createElement('span'); details.textContent = live ? item.case : item.type === 'video' ? item.case : 'Bấm để phân tích'; details.title = item.case;
    copy.append(label, details); button.append(imageWrap, copy);
    button.addEventListener('click', () => action(item));
    const credit = document.createElement('a'); credit.className = 'sample-credit';
    credit.href = item.source; credit.target = '_blank'; credit.rel = 'noopener noreferrer';
    credit.textContent = live ? 'Nguồn ảnh minh họa ↗' : 'Nguồn & giấy phép ↗';
    credit.title = `${item.author} · ${item.license} · ${item.modified || 'Giảm kích thước'}`;
    card.append(button, credit); return card;
  }

  // Tải mẫu đã chọn rồi đưa vào luồng xử lý.
  async function useFile(item) {
    if (loading) return;
    if (item.type === 'video' && document.querySelector('#start-video').disabled && typeof videoFile !== 'undefined' && videoFile) {
      toast('Hãy đợi hoặc hủy video đang xử lý trước khi chọn mẫu khác.', true); return;
    }
    loading = true;
    try {
      const response = await fetch(item.file);
      if (!response.ok) throw new Error('Không tải được file mẫu.');
      const blob = await response.blob();
      const isVideo = item.type === 'video';
      const file = new File([blob], item.file.split('/').pop(), {type: isVideo ? 'video/mp4' : 'image/jpeg'});
      const input = document.querySelector(isVideo ? '#video-input' : '#image-input');
      const transfer = new DataTransfer(); transfer.items.add(file); input.files = transfer.files;
      input.dispatchEvent(new Event('change', {bubbles:true}));
      if (!isVideo) document.querySelector('#classify-image').click();
    } catch (error) { toast(error.message || 'Không tải được file mẫu.', true); }
    finally { loading = false; }
  }

  // Điền URL stream mẫu và bắt đầu kết nối.
  function useLive(item) {
    const input = document.querySelector('#live-url');
    if (input.disabled) { toast('Dừng livestream hiện tại trước khi chọn mẫu khác.', true); return; }
    input.value = item.url; input.dispatchEvent(new Event('input', {bubbles:true}));
    document.querySelector('#live-start').click();
  }

  const images = makePanel(document.querySelector('#page-image .source-card'), 'Thử ảnh mẫu', 'Chọn một ảnh để phân loại ngay.');
  const videos = makePanel(document.querySelector('#page-video .source-card'), 'Thử video mẫu', 'Chọn video để xử lý và phân loại frame.');
  const live = makePanel(document.querySelector('#page-live .live-source'), 'Livestream gợi ý', 'Bấm để điền link và kết nối. Ảnh chỉ mang tính minh họa.', true);
  live.count.textContent = `${liveSamples.length} kênh`;
  liveSamples.forEach(item => live.list.append(makeCard(item, useLive, true)));
  fetch('/samples/manifest.json').then(response => {
    if (!response.ok) throw new Error('Không tải được danh sách mẫu.');
    return response.json();
  }).then(items => {
    for (const [kind, panel] of [['image', images], ['video', videos]]) {
      const matches = items.filter(item => item.type === kind);
      panel.count.textContent = `${matches.length} mẫu`;
      matches.forEach(item => panel.list.append(makeCard(item, useFile)));
    }
  }).catch(() => {
    for (const panel of [images, videos]) { const message=document.createElement('p'); message.className='sample-empty'; message.textContent='Không tải được mẫu. Vui lòng tải lại trang.'; panel.list.append(message); }
  });
})();
