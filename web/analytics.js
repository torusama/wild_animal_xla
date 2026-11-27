/* Local analysis workspace. Plot data comes from persisted backend observations. */
(() => {
 const palette={green:'#24664d',mint:'#77b79a',amber:'#d69c45',ink:'#233e35',muted:'#81958a',blue:'#6899ae'};
 const states=new Map(), charts=new Map();let model=null;
 const names={all:'Tổng quan sử dụng',image:'Phân tích ảnh',video:'Phân tích video',live:'Phân tích livestream'};
 const probabilityTitle='Xác suất mẫu gần nhất',probabilityCaption='Các lớp có xác suất cao nhất ở vùng được chọn làm nhãn ảnh/frame.';
 const fmt=(v,d=1)=>v==null?'—':Number(v).toLocaleString('vi-VN',{maximumFractionDigits:d});
 const pct=v=>v==null?'—':fmt(v*100,1)+'%';
 const localTime=value=>{const date=new Date(value);return new Date(date.getTime()-date.getTimezoneOffset()*60000).toISOString().slice(0,-1);};
 const statusChartId=kind=>kind+'-recognition-status';
 const titleLabel=v=>({classified:'Đã phân lớp',uncertain:'Unknown',no_detection:'Không phát hiện'}[v]||v);
 // Tải nội dung xuất về máy người dùng.
 function download(name,body,type='application/json'){
  const url=URL.createObjectURL(new Blob([body],{type}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1500);
 }
 // Tạo khung biểu đồ và các nút tải ảnh.
 function chartCard(id,title,caption,wide=false){return `<article class="insight-chart card ${wide?'insight-wide':''}"><div class="insight-chart-head"><div><h3>${title}</h3><p>${caption}</p></div><div class="chart-downloads"><button data-chart="${id}" data-format="png" title="Tải PNG độ phân giải cao">PNG</button><button data-chart="${id}" data-format="svg" title="Tải SVG vector cho report">SVG</button></div></div><div id="${id}" class="insight-plot"></div></article>`;}
 // Tạo khu vực xem lịch sử và thống kê phân tích.
 function panel(kind){return `<section class="insight-workspace" data-insight="${kind}"><div class="insight-heading"><div><div class="overline">WILDTRACK VISION / INSIGHTS</div><h2>${names[kind]}</h2><p>Lịch sử được lưu trên máy · biểu đồ có thể zoom, chọn nhãn và tải về.</p></div><span class="insight-live-badge"><i></i> Dữ liệu thực</span></div><div class="card insight-toolbar"><label>THỜI GIAN<select data-filter="days"><option value="0">Toàn bộ lịch sử</option><option value="1">24 giờ qua</option><option value="7">7 ngày qua</option><option value="30">30 ngày qua</option></select></label><label>NHÁNH PHÂN TÍCH<select data-filter="branch"><option value="original">Ảnh / frame gốc</option><option value="processed">Sau xử lý</option><option value="all">Cả hai nhánh</option></select></label><label class="insight-run-filter">LẦN PHÂN TÍCH<select data-filter="run"><option value="">Tất cả lịch sử</option></select></label><div class="insight-actions"><button class="button outline" data-action="refresh">Làm mới</button><a class="button outline" data-export="csv">CSV</a><a class="button primary" data-export="json">Tải dữ liệu</a></div></div><p class="insight-error hidden" role="alert"></p><div class="insight-kpis" id="${kind}-insight-kpis"></div><div class="insight-empty card hidden"><div class="insight-empty-mark">↗</div><h3>Biểu đồ bắt đầu từ lần phân tích đầu tiên</h3><p>Chạy phân loại để lưu nhãn, độ tin cậy, thời gian và các vùng động vật. Kết quả sẽ xuất hiện tại đây.</p></div><div class="insight-content"><div class="insight-grid">${kind!=='all'?chartCard(kind+'-probabilities',probabilityTitle,probabilityCaption,true):''}${chartCard(kind+'-labels','Các loài được dự đoán','Bấm một cột để xem riêng nhãn đó trên biểu đồ thời gian.')}${chartCard(kind+'-confidence','Phân bố độ tin cậy','Chỉ tính mẫu đã phân lớp; confidence không phải accuracy.')}${chartCard(kind+'-series','Dòng thời gian phân tích','Rê chuột xem nhãn; kéo để zoom, bấm đúp để đặt lại.',true)}${chartCard(kind+'-latency','Thời gian suy luận','Độ trễ từng mẫu suy luận, tính bằng mili giây.')}${chartCard(statusChartId(kind),'Trạng thái nhận diện','Phân biệt mẫu có nhãn, Unknown và không phát hiện động vật.')}${chartCard(kind+'-comparison','Ảnh hưởng của bộ lọc','So sánh hai nhánh của cùng ảnh/frame; thay đổi confidence không chứng minh tốt hơn.',true)}</div></div><div class="card insight-history"><div class="insight-chart-head"><div><h3>Lịch sử phân tích</h3><p>Chọn một lần chạy để xem biểu đồ riêng. Tối đa 100 lần gần nhất trong danh sách.</p></div></div><div class="insight-history-table"></div></div><p class="insight-footnote"></p></section>`;}
 const global=$('#page-analytics');
 global.innerHTML=`<div class="heading"><div><div class="overline">DỮ LIỆU / MODEL & HOẠT ĐỘNG</div><h1>Analytics Studio</h1><p>Từ kết quả đánh giá đến mỗi lần dự đoán — sẵn sàng cho báo cáo.</p></div><a class="button primary" href="/api/analytics/model/export">Tải báo cáo model</a></div><section class="model-overview card"><div><span class="model-eyebrow">MODEL ĐANG SỬ DỤNG</span><h2>WildTrack Vision</h2><p id="insight-model-description">Đang tải thông tin model…</p></div><div class="model-chips"><span>18 loài + Unknown</span><span>ConvNeXt Tiny</span><span>Bounding boxes</span></div></section><div class="insight-kpis" id="model-insight-kpis"></div><div class="insight-tabs" role="tablist" aria-label="Chỉ số model"><button class="active" data-model-tab="quality" role="tab" aria-selected="true">Chất lượng model</button><button data-model-tab="confusion" role="tab" aria-selected="false">Nhầm lẫn & độ tin cậy</button><button data-model-tab="training" role="tab" aria-selected="false">Dữ liệu & huấn luyện</button></div><div class="insight-grid model-view" data-model-view="quality">${chartCard('model-class-quality','Precision · Recall · F1 theo lớp','329 crop validation · 18 lớp mục tiêu, có thể xuất SVG để đưa vào report.',true)}${chartCard('model-evaluation','Các bộ dữ liệu đánh giá','Mỗi bộ có kích thước và mục đích khác nhau; các tỷ lệ không phải cùng một metric.')}${chartCard('model-localization','Khoanh vùng & phân lớp toàn cảnh','72 ảnh validation toàn cảnh đã tái sử dụng; đếm cả trường hợp detector bỏ sót.')}</div><div class="model-view hidden" data-model-view="confusion"><div class="insight-chart-controls"><label>MA TRẬN<select id="confusion-mode"><option value="counts">Số mẫu</option><option value="normalized">Chuẩn hóa theo nhãn thật (%)</option></select></label></div><div class="insight-grid">${chartCard('model-confusion','Ma trận nhầm lẫn','Hàng: nhãn thật · Cột: nhãn dự đoán · Unknown là nhãn từ chối.',true)}${chartCard('model-reliability','Confidence so với độ đúng','Biểu đồ calibration trên validation có nhãn. Đường chéo biểu diễn calibration lý tưởng.')}${chartCard('model-unknown','Khả năng trả Unknown','Tỷ lệ từ chối đúng trên ảnh ngoài danh sách / ảnh nền; không phải độ chính xác các loài.')}</div></div><div class="insight-grid model-view hidden" data-model-view="training">${chartCard('model-dataset','Dữ liệu 18 lớp mục tiêu','Số crop nguồn train và validation đã review; không tính các crop mở rộng là nguồn độc lập.',true)}${chartCard('model-training','Lịch sử học đầu phân lớp','Bước tối ưu của linear head, tách theo seed; không phải loss/epoch fine-tune backbone.',true)}</div>${panel('all')}`;
 for(const kind of ['image','video','live'])$('#page-'+kind).insertAdjacentHTML('beforeend',panel(kind));
 // Remove charts that are redundant, compare incompatible samples, or imply unsupported conclusions.
 for(const id of ['model-evaluation','model-training'])document.getElementById(id).closest('.insight-chart').remove();
 document.getElementById('model-localization').closest('.insight-chart').classList.add('insight-wide');
 for(const kind of ['image','video','live','all']){
  const suffixes=kind==='image'?['labels','confidence','series','latency','status','comparison']:kind==='all'?['confidence','series','latency','comparison']:['confidence','latency','comparison'];
  for(const suffix of suffixes)document.getElementById((suffix==='status'?statusChartId(kind):kind+'-'+suffix)).closest('.insight-chart').remove();
 }
 for(const kind of ['video','live']){
  const grid=document.querySelector(`[data-insight="${kind}"] .insight-grid`);
  for(const id of [kind+'-labels',kind+'-series',kind+'-probabilities',statusChartId(kind)])grid.append(document.getElementById(id).closest('.insight-chart'));
 }
 for(const kind of ['image','video','live']){
  const target=document.querySelector(`[data-insight="${kind}"] .insight-content`);
  target.insertAdjacentHTML('beforeend',`<div class="card insight-history observation-table"><div class="insight-chart-head"><div><h3>Kết quả theo mẫu</h3><p>Dữ liệu lưu từ backend</p></div></div><div class="insight-history-table" id="${kind}-observations"></div></div>`);
 }
 document.querySelector('[data-model-view="quality"]').insertAdjacentHTML('beforeend','<div class="card insight-history insight-wide"><div class="insight-chart-head"><div><h3>Chỉ số theo lớp</h3><p>Validation · 329 ảnh</p></div></div><div class="insight-history-table" id="model-class-table"></div></div>');
 // Keep charts and controls in focus; supporting methodology remains in the report export.
 global.querySelectorAll('.insight-chart-head p').forEach(el=>{el.hidden=true;});
 document.querySelectorAll('[data-insight] .insight-chart-head p').forEach(el=>{el.hidden=true;});
 for(const root of $$('[data-insight]')){
  const kind=root.dataset.insight;states.set(kind,{root,kind,run:'',days:0,branch:'original',revision:0,lastRefresh:0});
  root.addEventListener('change',e=>{const f=e.target.dataset.filter;if(!f)return;const s=states.get(kind);if(f==='days'){s.days=Number(e.target.value);s.run='';}else s[f]=e.target.value;load(kind);});
  root.querySelector('[data-action="refresh"]').addEventListener('click',()=>load(kind));
  root.querySelector('.insight-history-table').addEventListener('click',e=>{const b=e.target.closest('[data-run]');if(b){states.get(kind).run=b.dataset.run;load(kind);}});
 }
 const baseLayout={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{family:'Inter, Segoe UI, sans-serif',color:palette.ink,size:12},margin:{l:55,r:24,t:22,b:66},colorway:[palette.green,palette.mint,palette.amber,palette.blue],hovermode:'closest',hoverlabel:{bgcolor:'#183f30',font:{color:'#fff',size:12},bordercolor:'#183f30'},legend:{orientation:'h',y:-.23},xaxis:{gridcolor:'#edf2ee',zeroline:false},yaxis:{gridcolor:'#edf2ee',zeroline:false},bargap:.35,barcornerradius:8,transition:{duration:350,easing:'cubic-in-out'},uirevision:'insights'};
 // Vẽ dữ liệu qua bộ chuyển đổi ECharts.
 async function plot(id,traces,layout={},options={}){
  const el=document.getElementById(id);if(!el)return;
  await WildCharts.render(id,traces,{...baseLayout,...layout},options);charts.set(id,{traces,layout});
 }
 // Hiển thị trạng thái khi biểu đồ chưa có dữ liệu.
 function emptyPlot(id,text){return plot(id,[],{xaxis:{visible:false},yaxis:{visible:false},annotations:[{text,x:.5,y:.5,xref:'paper',yref:'paper',showarrow:false,font:{color:palette.muted,size:13}}]});}
 // Tạo ô hiển thị một chỉ số thống kê.
 function kpi(label,value,caption){return `<article class="insight-kpi"><span>${label}</span><strong>${value}</strong><small>${caption}</small></article>`;}
 // Lấy dữ liệu phân tích theo bộ lọc hiện tại.
 async function load(kind){
  const s=states.get(kind);if(!s)return;const revision=++s.revision;
  const params=new URLSearchParams({kind,branch:s.branch,days:s.days});if(s.run)params.set('run_id',s.run);
  const root=s.root,error=root.querySelector('.insight-error');
  try{
   const data=await request('/api/analytics?'+params);if(revision!==s.revision)return;s.data=data;error.classList.add('hidden');
   // Run options must come from the unfiltered history, so users can leave the current run.
   const history=s.run?await request('/api/analytics?'+new URLSearchParams({kind,branch:s.branch,days:s.days})):data;if(revision!==s.revision)return;
   const select=root.querySelector('[data-filter="run"]');select.innerHTML=`<option value="">${kind==='all'?'Tất cả lịch sử':'Chọn lần phân tích'}</option>`+history.runs.map(r=>`<option value="${r.id}">${escapeHTML(r.source)} · ${new Date(r.created_at).toLocaleString('vi-VN')}</option>`).join('');select.value=s.run;
   root.querySelector('[data-filter="days"]').value=s.days;root.querySelector('[data-filter="branch"]').value=s.branch;
   for(const a of root.querySelectorAll('[data-export]'))a.href='/api/analytics/export?'+params+'&format='+a.dataset.export;
   const waiting=kind!=='all'&&!s.run;
   const t=waiting?{runs:0,samples:0,mean_confidence:null,mean_latency_ms:null,p95_latency_ms:null}:data.totals;
   $('#'+kind+'-insight-kpis').innerHTML=kpi('Lần phân tích',fmt(t.runs,0),'Theo bộ lọc đang chọn')+kpi('Mẫu suy luận',fmt(t.samples,0),s.branch==='all'?'Đếm riêng từng nhánh':'Chỉ nhánh đang chọn')+kpi('Confidence trung bình',t.mean_confidence==null?'—':fmt(t.mean_confidence)+'%','Chỉ mẫu đã phân lớp')+kpi('Độ trễ trung bình',t.mean_latency_ms==null?'—':fmt(t.mean_latency_ms,0)+' ms','P95: '+fmt(t.p95_latency_ms,0)+' ms');
   root.querySelector('.insight-empty').classList.toggle('hidden',!!t.samples);root.querySelector('.insight-content').classList.toggle('hidden',!t.samples);
   root.querySelector('.insight-empty h3').textContent=waiting?'Sẵn sàng phân tích':(kind==='video'||kind==='live')&&s.run?'Đang chờ frame được phân tích':'Chưa có kết quả phân loại';
   root.querySelector('.insight-empty p').textContent=waiting?'Chọn ảnh hoặc video và chạy phân loại để xem biểu đồ tại đây.':(kind==='video'||kind==='live')&&s.run?'Biểu đồ sẽ cập nhật khi model xử lý xong từng frame.':'Bật phân loại để xem kết quả.';
   root.querySelector('.insight-footnote').textContent=data.note+(data.series_downsample_step>1?` Biểu đồ thời gian lấy 1/${data.series_downsample_step} mẫu; CSV/JSON giữ toàn bộ dữ liệu.`:'');
   root.querySelector('.insight-history-table').innerHTML=history.runs.length?`<table><thead><tr><th>Nguồn</th><th>Chức năng</th><th>Thời gian</th><th>Mẫu</th><th>Trạng thái</th><th></th></tr></thead><tbody>${history.runs.map(r=>`<tr><td>${escapeHTML(r.source)}</td><td>${escapeHTML({image:'Ảnh',video:'Video',live:'Live'}[r.kind])}</td><td>${new Date(r.created_at).toLocaleString('vi-VN')}</td><td>${fmt(r.samples,0)}</td><td><span class="insight-state">${escapeHTML({complete:'Hoàn tất',stopped:'Đã dừng',running:'Đang chạy',cancelled:'Đã hủy',error:'Lỗi',interrupted:'Gián đoạn'}[r.state]||r.state)}</span></td><td><button class="button subtle" data-run="${r.id}">Xem</button></td></tr>`).join('')}</tbody></table>`:'<p class="hint">Chưa có lịch sử trong khoảng thời gian này.</p>';
   if(kind!=='all'){
    const table=document.getElementById(kind+'-observations');
    table.innerHTML=data.series.length?`<table><thead><tr><th>Mẫu</th><th>Nhánh</th><th>Nhãn dự đoán</th><th>Trạng thái</th><th>Confidence</th><th>Thời gian xử lý</th></tr></thead><tbody>${data.series.slice(-30).reverse().map(r=>`<tr><td>${r.position!=null?fmt(r.position,2)+' s':escapeHTML(r.sample_key)}</td><td>${r.branch==='original'?'Gốc':'Sau xử lý'}</td><td>${escapeHTML(r.class_name)}</td><td>${escapeHTML(titleLabel(r.status))}</td><td>${r.status==='classified'?fmt(r.confidence)+'%':'—'}</td><td>${fmt(r.inference_ms,0)} ms</td></tr>`).join('')}</tbody></table>${data.series.length>30||data.series_downsample_step>1?'<p class="hint">Hiển thị tối đa 30 mẫu từ dữ liệu biểu đồ; tải CSV để xem đầy đủ.</p>':''}`:'<p class="hint">Chưa có kết quả.</p>';
   }
   if(!t.samples)return;
   await renderUsage(s,data);
  }catch(e){if(revision===s.revision){error.textContent='Không tải được phân tích: '+e.message;error.classList.remove('hidden');}}
 }
 // Cập nhật thống kê và lịch sử của lần phân tích.
 async function renderUsage(s,data){
  const k=s.kind,labels=data.labels.slice().reverse();
  if(k!=='all'){
   const branches=Object.entries(data.latest||{}).filter(([branch])=>s.branch==='all'||branch===s.branch);
   const reference=branches.find(([,r])=>r.payload.class_names?.length);
   if(reference&&branches.some(([,r])=>r.status!=='no_detection')){
    const classNames=reference[1].payload.class_names;
    const order=classNames.map((label,i)=>({label,i,value:Math.max(...branches.map(([,r])=>r.payload.probabilities[i]||0))})).sort((a,b)=>b.value-a.value).slice(0,8);
    await plot(k+'-probabilities',branches.map(([branch,r],i)=>({type:'bar',name:branch==='original'?'Gốc':'Sau xử lý',x:order.map(q=>q.label==='unknown'?'Unknown':q.label),y:order.map(q=>(r.payload.probabilities[q.i]||0)*100),marker:{color:i?palette.amber:palette.green},hovertemplate:'%{x}: %{y:.2f}%<extra>%{fullData.name}</extra>'})),{barmode:'group',yaxis:{range:[0,103],title:{text:'Xác suất model (%)'}}});
   }else await emptyPlot(k+'-probabilities',reference?'Không phát hiện động vật trong mẫu gần nhất.':'Phân loại mẫu mới để xem xác suất theo lớp.');
  }
  if(labels.length)await plot(k+'-labels',[{type:'bar',orientation:'h',y:labels.map(r=>r.label),x:labels.map(r=>r.count),marker:{color:palette.green},hovertemplate:'%{y}: %{x} mẫu<extra></extra>'}],{margin:{l:100,r:24,t:18,b:45},xaxis:{title:{text:'Số mẫu dự đoán'}},yaxis:{automargin:true}},{onClick:e=>{if(k==='all')return;const label=e.points[0].y;renderSeries(s,data,label);toast('Đang xem '+label+' · Làm mới để xem lại tất cả');}});
  else await emptyPlot(k+'-labels','Chưa có mẫu đủ điều kiện để gán nhãn loài.');
  await plot(k+'-confidence',[{type:'bar',x:data.confidence_histogram.counts.map((_,i)=>`${i*10}–${(i+1)*10}%`),y:data.confidence_histogram.counts,marker:{color:palette.mint},hovertemplate:'%{x}: %{y} mẫu<extra></extra>'}],{yaxis:{title:{text:'Số mẫu'}},xaxis:{title:{text:'Confidence dự đoán'}}});
  await renderSeries(s,data);
  const videoTime=k==='video'&&s.run&&data.series.every(r=>r.position!=null);
  await plot(k+'-latency',[{type:'scatter',mode:'lines+markers',x:data.series.map(r=>videoTime?r.position:localTime(r.observed_at)),y:data.series.map(r=>r.inference_ms),line:{color:palette.blue,width:2},marker:{size:4},hovertemplate:'%{x}<br>%{y:.0f} ms<extra></extra>'}],{xaxis:{type:videoTime?'linear':'date',title:{text:videoTime?'Thời điểm trong video (giây)':'Thời điểm phân tích (giờ máy)'}},yaxis:{title:{text:'Mili giây'}}});
  await plot(statusChartId(k),[{type:'pie',hole:.7,labels:data.statuses.map(r=>titleLabel(r.label)),values:data.statuses.map(r=>r.count),marker:{colors:data.statuses.map(r=>r.label==='classified'?palette.green:r.label==='uncertain'?palette.amber:'#c8d6ce')},textinfo:'percent',hovertemplate:'%{label}<br>%{value} mẫu · %{percent}<extra></extra>'}],{margin:{l:20,r:20,t:12,b:55},showlegend:true});
  const c=data.comparison;
  if(c.pairs)await plot(k+'-comparison',[{type:'bar',x:['Ảnh / frame gốc','Sau xử lý'],y:c.branches.map(r=>r.mean_confidence),marker:{color:[palette.green,palette.amber]},hovertemplate:'%{x}: %{y:.1f}%<extra></extra>'}],{yaxis:{range:[0,100],title:{text:'Confidence trung bình (%)'}},annotations:[{text:`${c.pairs} cặp · ${c.changed} cặp đổi nhãn · Δ confidence ${fmt(c.confidence_delta)} điểm %`,xref:'paper',yref:'paper',x:.5,y:1.08,showarrow:false,font:{size:12,color:palette.muted}}]});
  else await emptyPlot(k+'-comparison','Chạy “Xử lý & phân loại” để so sánh hai nhánh của cùng mẫu.');
 }
 // Vẽ dòng thời gian của các dự đoán.
 async function renderSeries(s,data,label=null){
  const rows=label?data.series.filter(r=>r.class_name===label):data.series;
  const videoTime=s.kind==='video'&&s.run&&rows.every(r=>r.position!=null);
  return plot(s.kind+'-series',['original','processed'].map((b,i)=>{const group=rows.filter(r=>r.branch===b);if(videoTime)group.sort((a,b)=>a.position-b.position);return {type:'scatter',mode:'markers+lines',name:b==='original'?'Gốc':'Sau xử lý',x:group.map(r=>videoTime?r.position:localTime(r.observed_at)),y:group.map(r=>r.confidence),text:group.map(r=>`${r.class_name} · ${titleLabel(r.status)}${r.position!=null?' · '+fmt(r.position)+'s':''}`),marker:{color:i?palette.amber:palette.green,size:8,line:{color:'#fff',width:2}},line:{width:2.5,shape:'spline',smoothing:.7},fill:i?'none':'tozeroy',fillcolor:'rgba(93,170,129,.10)',hovertemplate:'%{text}<br>Confidence %{y:.1f}%<br>%{x}<extra></extra>'};}),{xaxis:{type:videoTime?'linear':'date',title:{text:videoTime?'Thời điểm trong video (giây)':'Thời điểm phân tích (giờ máy)'}},yaxis:{range:[0,101],title:{text:'Confidence (%)'}},title:label?{text:label,font:{size:14}}:undefined});
 }
 // Nạp báo cáo và vẽ các biểu đồ đánh giá model.
 async function loadModel(){
  try{
   model=await request('/api/analytics/model');if(!model.metrics){$('#insight-model-description').textContent='Chưa có báo cáo đánh giá model.';return;}
   $('#insight-model-description').textContent=model.method;
   const m=model.metrics;$('#model-insight-kpis').innerHTML=kpi('Accuracy validation',pct(m.known_accuracy),`${m.known_n} crop đã review AI`)+kpi('Macro F1 validation',fmt(m.known_macro_f1,3),'Trung bình trên 18 lớp')+kpi('Ảnh bổ sung đúng',`${Math.round(m.fresh_known.accuracy*m.fresh_known.n)}/${m.fresh_known.n}`,'Mẫu nhỏ đã review AI')+kpi('Định vị + phân lớp đúng',`${model.localization.models.candidate.target_classified_correct}/${model.localization.models.candidate.n}`,'Ảnh toàn cảnh validation');
   $('#model-class-table').innerHTML=`<table><thead><tr><th>Lớp</th><th>Precision</th><th>Recall</th><th>F1</th><th>Số ảnh</th></tr></thead><tbody>${model.per_class.map(r=>`<tr><td>${escapeHTML(r.label)}</td><td>${fmt(r.precision,3)}</td><td>${fmt(r.recall,3)}</td><td>${fmt(r['f1-score'],3)}</td><td>${fmt(r.support,0)}</td></tr>`).join('')}</tbody></table>`;
   await plot('model-class-quality',['precision','recall','f1-score'].map((metric,i)=>({type:'bar',name:{precision:'Precision',recall:'Recall','f1-score':'F1'}[metric],x:model.per_class.map(r=>r.label),y:model.per_class.map(r=>r[metric]),marker:{color:[palette.green,palette.mint,palette.amber][i]},customdata:model.per_class.map(r=>r.support),hovertemplate:'%{x}<br>%{y:.3f}<br>Support: %{customdata}<extra>%{fullData.name}</extra>'})),{barmode:'group',yaxis:{range:[0,1.06],title:{text:'Điểm (0–1)'}},xaxis:{tickangle:-35},margin:{l:50,r:24,t:20,b:100}});
   const benchmarks=[['Validation',m.known_accuracy,m.known_n],['Ảnh bổ sung',m.fresh_known.accuracy,m.fresh_known.n],['Detector crops',m.detector_crops.accuracy,m.detector_crops.n]];
   await plot('model-evaluation',[{type:'bar',x:benchmarks.map(r=>r[0]),y:benchmarks.map(r=>r[1]*100),customdata:benchmarks.map(r=>r[2]),marker:{color:[palette.green,palette.mint,palette.blue]},hovertemplate:'%{x}: %{y:.1f}%<br>n = %{customdata}<extra></extra>'}],{yaxis:{range:[0,103],title:{text:'Độ đúng crop (%)'}}});
   await plot('model-localization',[{type:'bar',name:'Định vị đúng',x:['Baseline đã đo','WildTrack Vision'],y:['baseline','candidate'].map(k=>model.localization.models[k].target_detected),marker:{color:palette.mint}},{type:'bar',name:'Định vị + phân lớp đúng',x:['Baseline đã đo','WildTrack Vision'],y:['baseline','candidate'].map(k=>model.localization.models[k].target_classified_correct),marker:{color:palette.green}}],{barmode:'group',yaxis:{range:[0,72],title:{text:'Số ảnh trong 72 ảnh'}}});
   await renderConfusion();
   await plot('model-reliability',[{type:'scatter',mode:'lines',name:'Lý tưởng',x:[0,1],y:[0,1],line:{color:'#bbc9c1',dash:'dash'}},{type:'scatter',mode:'lines+markers',name:'Validation thực đo',x:model.reliability.map(r=>r.confidence),y:model.reliability.map(r=>r.accuracy),customdata:model.reliability.map(r=>r.n),line:{color:palette.green},marker:{size:10},hovertemplate:'Confidence %{x:.1%}<br>Độ đúng %{y:.1%}<br>n = %{customdata}<extra></extra>'}],{xaxis:{range:[0,1],tickformat:'.0%',title:{text:'Confidence trung bình'}},yaxis:{range:[0,1.03],tickformat:'.0%',title:{text:'Tỷ lệ dự đoán đúng'}},annotations:[{text:'ECE: '+fmt(model.ece,3),xref:'paper',yref:'paper',x:.08,y:.9,showarrow:false}]});
   const unknown=[['Ngoài lớp · bộ cũ',m.outside],['Ngoài lớp · đa dạng',m.diverse_unknown],['Ảnh nền',m.background],['Diagnostic phát triển',m.diagnostic]];
   await plot('model-unknown',[{type:'bar',orientation:'h',y:unknown.map(r=>r[0]),x:unknown.map(r=>r[1].recall*100),customdata:unknown.map(r=>`${r[1].rejected}/${r[1].n}`),marker:{color:palette.amber},hovertemplate:'%{y}<br>%{customdata} · %{x:.1f}%<extra></extra>'}],{margin:{l:160,r:24,t:20,b:65},xaxis:{range:[0,103],title:{text:'Tỷ lệ trả Unknown đúng (%)'}}});
   await plot('model-dataset',['train','validation'].map((k,i)=>({type:'bar',name:k==='train'?'Train':'Validation',x:model.dataset.map(r=>r.label),y:model.dataset.map(r=>r[k]),marker:{color:i?palette.mint:palette.green}})),{barmode:'group',xaxis:{tickangle:-35},yaxis:{title:{text:'Số crop nguồn'}},margin:{l:55,r:24,t:20,b:100}});
   await plot('model-training',[42,43].map((seed,i)=>{const r=model.history.filter(r=>r.seed===seed);return {type:'scatter',mode:'lines+markers',name:'Seed '+seed,x:r.map(r=>r.epoch),y:r.map(r=>r.tight_macro_f1),line:{color:i?palette.amber:palette.green},marker:{size:4},hovertemplate:'Bước %{x}<br>F1 %{y:.4f}<extra>%{fullData.name}</extra>'};}),{xaxis:{title:{text:'Bước tối ưu đầu phân lớp'}},yaxis:{title:{text:'Macro F1 validation'}},shapes:[{type:'line',xref:'x',x0:model.selected_step,x1:model.selected_step,yref:'paper',y0:0,y1:1,line:{dash:'dot',color:palette.muted}}]});
  }catch(e){$('#insight-model-description').textContent='Không tải được báo cáo: '+e.message;}
 }
 // Vẽ ma trận nhầm lẫn theo chế độ đã chọn.
 async function renderConfusion(){
  if(!model)return;const normalized=$('#confusion-mode').value==='normalized';
  const z=model.confusion.matrix.map(row=>{const sum=row.reduce((a,b)=>a+b,0);return row.map(v=>normalized?(sum?v/sum*100:0):v);});
  return plot('model-confusion',[{type:'heatmap',x:model.confusion.labels,y:model.confusion.labels,z,colorscale:[[0,'#f3f8f4'],[.3,'#a9d5bc'],[1,palette.green]],colorbar:{title:{text:normalized?'%':'Mẫu'}},hovertemplate:'Thật: %{y}<br>Dự đoán: %{x}<br>%{z:.1f}'+(normalized?'%':' mẫu')+'<extra></extra>'}],{height:590,margin:{l:110,r:30,t:20,b:110},xaxis:{title:{text:'Nhãn dự đoán'},tickangle:-40,side:'bottom'},yaxis:{title:{text:'Nhãn thật'},autorange:'reversed'}});
 }
 $('#confusion-mode').addEventListener('change',renderConfusion);
 for(const tab of $$('[data-model-tab]'))tab.addEventListener('click',()=>{$$('[data-model-tab]').forEach(b=>{b.classList.toggle('active',b===tab);b.setAttribute('aria-selected',String(b===tab));});$$('[data-model-view]').forEach(v=>v.classList.toggle('hidden',v.dataset.modelView!==tab.dataset.modelTab));resizeVisible();});
 document.addEventListener('click',async e=>{const b=e.target.closest('[data-chart]');if(!b)return;try{await WildCharts.save(b.dataset.chart,b.dataset.format);}catch(err){toast('Không tải được biểu đồ: '+err.message,true);}});
 // Điều chỉnh kích thước các biểu đồ đang hiển thị.
 function resizeVisible(){requestAnimationFrame(()=>WildCharts.resize());}
 window.WildTrackAnalytics={open(kind){if(kind==='analytics'){if(!model)loadModel();load('all');}else if(states.has(kind))load(kind);resizeVisible();},useRun(kind,id){const s=states.get(kind);if(s&&id){const changed=s.run!==id;s.run=id;if(changed||Date.now()-s.lastRefresh>2000){s.lastRefresh=Date.now();load(kind);}}},clearCurrent(kind){const s=states.get(kind);if(s){s.run='';s.lastRefresh=0;load(kind);}},refresh:load};
 window.addEventListener('resize',resizeVisible);
 setInterval(()=>{if($('#page-live').classList.contains('active')&&typeof liveId!=='undefined'&&liveId)load('live');},6000);
 load('image');
})();
