const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const escapeHTML = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icon = name => `<svg><use href="#icon-${name}"></use></svg>`;
let imageFile = null, videoFile = null, jobId = null, pollTimer = null;
let pendingImage = null, imageTimer = null, toastTimer = null, imageModeTouched = false;
const defaults = {brightness:0,contrast:1,saturation:1,rotation:0,translate_x:0,translate_y:0,scale:1,resize:1,gaussian:1,median:1,logarithm:false,equalize:false,flip:false,interpolation:'bilinear'};
const configs = {image:{...defaults},video:{...defaults},live:{...defaults}};
// Hiển thị thông báo ngắn trên giao diện.
function toast(message, error=false){const el=$('#toast');el.textContent=message;el.classList.toggle('error',error);el.classList.remove('hidden');clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.add('hidden'),4500)}
// Gửi request JSON và chuyển lỗi API thành thông báo.
async function request(url, options){const res=await fetch(url,options);if(!res.ok){let msg;try{msg=(await res.json()).detail}catch{msg=res.statusText}throw new Error(typeof msg==='string'?msg:'Yêu cầu không hợp lệ')}return res.json()}
// Chuyển trang và quản lý phiên đang chạy.
function showPage(name){if(name!=='live')stopLive();if(name!=='video'&&typeof stopVideoPlayback==='function')stopVideoPlayback();$$('.page').forEach(p=>p.classList.toggle('active',p.id==='page-'+name));$$('.nav-item').forEach(b=>b.classList.toggle('active',b.dataset.page===name));$('#breadcrumb').textContent=({image:'Image Lab',video:'Video Lab',live:'Live Stream',review:'Review dữ liệu',analytics:'Analytics'})[name];if(name==='live'&&typeof warmupLiveModel==='function')warmupLiveModel();if(name==='video'&&typeof warmupVideoModel==='function')warmupVideoModel();if(name==='analytics')loadAnalytics();else window.WildTrackAnalytics?.open(name);window.scrollTo(0,0)}
$$('.nav-item').forEach(b=>b.addEventListener('click',()=>showPage(b.dataset.page)));

const ranges={brightness:['Độ sáng',-100,100,1],contrast:['Tương phản',0,3,.05],saturation:['Bão hòa',0,3,.05],rotation:['Góc xoay',-180,180,1],translate_x:['Dịch ngang',-200,200,1],translate_y:['Dịch dọc',-200,200,1],scale:['Tỉ lệ affine',.25,2,.05],resize:['Resize',.25,2,.05],gaussian:['Gaussian',1,31,2],median:['Median',1,31,2]};
// Tạo slider điều chỉnh một tham số filter.
function rangeHTML(key,config){let [label,min,max,step]=ranges[key];return `<div class="range-row"><div class="range-heading"><span>${label}</span><output>${config[key]}</output></div><input type="range" data-key="${key}" min="${min}" max="${max}" step="${step}" value="${config[key]}" aria-label="${label}"><div class="range-limits"><span>${min}</span><span>${max}</span></div></div>`}
// Tạo checkbox cho một tùy chọn filter.
function checkHTML(key,label,config){return `<label class="check-row"><input type="checkbox" data-key="${key}" ${config[key]?'checked':''}> ${label}</label>`}
// Tạo bộ điều khiển filter cho từng chế độ.
function renderControls(kind){const config=configs[kind];const root=$(`#${kind}-controls`);root.innerHTML=`<details class="control-group" open><summary>Màu sắc</summary>${['brightness','contrast','saturation'].map(x=>rangeHTML(x,config)).join('')}${checkHTML('logarithm','Biến đổi logarithm',config)}${checkHTML('equalize','Cân bằng histogram ảnh xám (Lab01)',config)}</details><details class="control-group"><summary>Hình học</summary>${checkHTML('flip','Lật ngang',config)}${['rotation','translate_x','translate_y','scale','resize'].map(x=>rangeHTML(x,config)).join('')}<label class="field-label">NỘI SUY</label><select data-key="interpolation"><option value="bilinear">Bilinear</option><option value="nearest">Nearest neighbor</option></select></details><details class="control-group"><summary>Làm mịn</summary>${['gaussian','median'].map(x=>rangeHTML(x,config)).join('')}<p class="hint">Kernel 1 nghĩa là tắt bộ lọc.</p></details>`;root.querySelector('[data-key="interpolation"]').value=config.interpolation;$$('[data-key]',root).forEach(el=>el.addEventListener('input',()=>{config[el.dataset.key]=el.type==='checkbox'?el.checked:el.type==='range'?Number(el.value):el.value;if(el.type==='range')el.parentElement.querySelector('output').textContent=el.value;if(kind==='image')scheduleImage();if(kind==='live')liveFilterChanged();if(kind==='video'&&typeof videoFilterChanged==='function')videoFilterChanged()}))}
renderControls('image');renderControls('video');renderControls('live');
const videoReset=document.createElement('button');videoReset.className='button subtle';videoReset.textContent='Đặt lại bộ lọc';videoReset.addEventListener('click',()=>{configs.video={...defaults};renderControls('video');if(typeof videoFilterChanged==='function')videoFilterChanged()});$('#video-controls').before(videoReset);
$('#reset-image').addEventListener('click',()=>{configs.image={...defaults};renderControls('image');scheduleImage()});
// Đợi người dùng ngừng chỉnh rồi cập nhật ảnh.
function scheduleImage(){clearTimeout(imageTimer);if(pendingImage){pendingImage.abort();pendingImage=null}if(imageFile){$('#classify-image').disabled=false;$('#classify-image').textContent='Phân loại ảnh';$('#prediction-card').classList.remove('hidden');$('#predictions').textContent='Chỉnh ảnh xong, bấm Phân loại ảnh để xem kết quả.';imageTimer=setTimeout(()=>processImage('process'),250)}}
// Gửi ảnh và filter đến API rồi cập nhật kết quả.
async function processImage(mode){if(!imageFile)return;if(pendingImage)pendingImage.abort();const controller=new AbortController();pendingImage=controller;const form=new FormData();form.append('file',imageFile);form.append('config',JSON.stringify(configs.image));form.append('mode',mode);form.append('model',$('#image-model').value);$('#image-timing').textContent='Đang xử lý...';if(mode!=='process'){$('#prediction-card').classList.remove('hidden');$('#predictions').textContent='Đang phân loại ảnh, vui lòng chờ...';$('#classify-image').disabled=true;$('#classify-image').textContent='Đang phân loại...'}try{const data=await request('/api/image',{method:'POST',body:form,signal:controller.signal});if(controller!==pendingImage)return;$('#image-original').src=data.original_annotated||data.original;$('#image-processed').src=data.processed_annotated||data.processed;$('#image-empty').classList.add('hidden');$('#image-preview').classList.remove('hidden');$('#download-image').href=data.processed;$('#download-image').classList.remove('disabled');$('#image-meta').textContent=`${data.width} × ${data.height} px`;$('#image-timing').textContent=`Filter ${data.filter_ms.toFixed(1)} ms`;if(mode!=='process'){renderPredictions(data);window.WildTrackAnalytics?.useRun('image',data.analysis_run_id)}}catch(e){if(e.name!=='AbortError' && controller===pendingImage){$('#image-timing').textContent='Không xử lý được';if(mode!=='process')$('#predictions').textContent='Không phân loại được: '+e.message;toast(e.message,true)}}finally{if(controller===pendingImage){pendingImage=null;$('#classify-image').disabled=false;$('#classify-image').textContent='Phân loại ảnh'}}}
// Hiển thị nhãn, xác suất và nút tải kết quả.
function renderPredictions(data){const entries=Object.entries(data.predictions);$('#prediction-card').classList.toggle('hidden',!entries.length);$('#predictions').innerHTML=`<div class="prediction-grid">${entries.map(([key,p])=>`<div class="prediction-box"><span>${key==='original'?'Ảnh gốc':'Ảnh đã xử lý'} · ${p.selection==='highest_species_confidence'?'Nhãn ảnh: vùng tự tin nhất':'Top 1'}</span><strong>${escapeHTML(p.class_name)}</strong><span>Độ tin cậy ${p.confidence.toFixed(1)}% · ${p.inference_ms.toFixed(1)} ms</span><details class="control-group"><summary>Tất cả lớp</summary>${p.probabilities.map((v,i)=>`<div class="bar-row"><span class="bar-name">${escapeHTML(data.classes[i])}</span><span class="bar-track"><span class="bar-fill" style="display:block;width:${Math.max(0,Math.min(100,v*100))}%"></span></span><span>${(v*100).toFixed(1)}%</span></div>`).join('')}</details></div>`).join('')}</div><div style="margin-top:14px"><a class="button outline" download="prediction.json" href="data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify({filters:configs.image,predictions:data.predictions},null,2))}">Tải kết quả JSON</a></div>`}
// Kiểm tra và chọn ảnh đầu vào để xử lý.
function chooseImage(file){if(!file)return;if(!['image/jpeg','image/png'].includes(file.type)){toast('Vui lòng chọn ảnh JPG hoặc PNG.',true);return}window.WildTrackAnalytics?.clearCurrent('image');imageFile=file;$('#image-file-name').textContent=file.name;$('#classify-image').disabled=false;scheduleImage()}
$('#image-input').addEventListener('change',e=>chooseImage(e.target.files[0]));$('#image-mode').addEventListener('change',()=>{imageModeTouched=true;scheduleImage()});$('#image-model').addEventListener('change',scheduleImage);
$('#classify-image').addEventListener('click',()=>{if(!imageFile)return;clearTimeout(imageTimer);if($('#image-mode').value==='process')$('#image-mode').value='combined';imageModeTouched=true;processImage($('#image-mode').value)});
const renderBasePredictions=renderPredictions;
renderPredictions=function(data){
  renderBasePredictions(data);
  $$('.prediction-box',$('#predictions')).forEach((box,index)=>{
    const branch=Object.keys(data.predictions)[index], prediction=data.predictions[branch];
    const button=document.createElement('button');button.className='button outline';button.textContent='Tải ảnh có nhãn';button.style.marginTop='12px';
    button.addEventListener('click',()=>{const image=new Image();image.onload=()=>{const canvas=document.createElement('canvas');canvas.width=image.width;canvas.height=image.height;const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0);ctx.font=`bold ${Math.max(16,Math.round(image.width/35))}px sans-serif`;ctx.lineWidth=4;ctx.strokeStyle='black';ctx.fillStyle='white';const label=`${prediction.class_name} ${prediction.confidence.toFixed(1)}%`;ctx.strokeText(label,10,30);ctx.fillText(label,10,30);const link=document.createElement('a');link.download=branch+'_prediction.png';link.href=canvas.toDataURL('image/png');link.click()};image.src=data[branch]});box.append(button);
  });
};
const drop=$('#image-empty');for(const event of ['dragenter','dragover'])drop.addEventListener(event,e=>{e.preventDefault();drop.classList.add('dragover')});for(const event of ['dragleave','drop'])drop.addEventListener(event,e=>{e.preventDefault();drop.classList.remove('dragover')});drop.addEventListener('drop',e=>chooseImage(e.dataTransfer.files[0]));
// Tạo bảng từ các dòng dữ liệu đã nhận.
function tableHTML(rows){if(!rows.length)return '<div class="small-empty">Chưa có dữ liệu.</div>';const keys=Object.keys(rows[0]);return `<table><thead><tr>${keys.map(k=>`<th>${escapeHTML(k)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${keys.map(k=>`<td>${escapeHTML(typeof row[k]==='number'?Number(row[k].toFixed(3)):row[k])}</td>`).join('')}</tr>`).join('')}</tbody></table>`}
// Mở trang thống kê phân tích.
function loadAnalytics(){window.WildTrackAnalytics?.open('analytics')}
request('/api/status').then(data=>{
 for(const id of ['image-model','video-model','live-model']){
  const select=$('#'+id);select.innerHTML=`<option value="wildtrack">${escapeHTML(data.model_name||'WildTrack Vision')}</option>`;select.value='wildtrack';
 }
 if(data.model_ready&&data.runtime_available&&!imageModeTouched){$('#image-mode').value='combined';scheduleImage()}
 $('#model-status').textContent=data.model_ready?'WildTrack Vision sẵn sàng':'Chưa có model';
 const hint=data.model_ready?'18 loài + Unknown. Nhãn ảnh lấy từ vùng động vật có độ tin cậy cao nhất.':'Model chưa sẵn sàng; vẫn có thể sử dụng bộ lọc.';
 for(const id of ['model-hint','video-model-hint','live-model-hint'])$('#'+id).textContent=hint;
}).catch(()=>{$('#model-status').textContent='Không kết nối được API'});

// Refresh only when local development mode reports a changed server or asset.
// Tải lại trang khi source phát triển thay đổi.
(function watchDevelopmentChanges(){
 let version=null;
 // Kiểm tra trạng thái cần đồng bộ với giao diện.
 async function check(){
  try{
   const res=await fetch('/api/dev-version',{cache:'no-store'});
   if(!res.ok)return;
   const data=await res.json();
   if(!data.enabled)return;
   if(version!==null&&version!==data.version){location.reload();return}
   version=data.version;
  }catch{ /* The server may be restarting; try again on the next poll. */ }
 }
 check();setInterval(check,2000);
})();
