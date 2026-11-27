let videoSession=null, videoGeneration=0, videoBusy=false, videoFrames=[], videoSelected=null, videoOverlayResult=null, videoObjectUrl=null, videoSeekRevision=0;
let videoEditRevision=0, videoEditTimer=null, videoManualBusy=false;
let videoCaptureQueue=[], videoInferenceQueue=[], videoCaptureBusy=false, videoDecoder=null, videoRetryDecoder=null;
let videoNextSecond=0, videoSampled=0, videoCaptured=0, videoClassified=0, videoFailed=0, videoLastLabelTime=-1;
const videoPlayer=$('#video-player'), videoCanvas=$('#video-overlay');
// Yêu cầu nạp trước model cho video.
function warmupVideoModel(){const model=$('#video-model')?.value;if(model)fetch('/api/live/warmup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model})}).catch(()=>{})}
const videoTime=t=>{const s=Math.max(0,Math.floor(t||0));return `${String(Math.floor(s/60)).padStart(2,'0')}:${String(s%60).padStart(2,'0')}`};
// Xóa khung nhận diện trên video đang phát.
function clearVideoOverlay(){videoOverlayResult=null;videoCanvas.getContext('2d').clearRect(0,0,videoCanvas.width,videoCanvas.height);videoCanvas.classList.add('hidden')}
// Vẽ box nếu dự đoán còn khớp frame đang phát.
function drawVideoOverlay(){
  const result=videoOverlayResult;
  if(!result || videoPlayer.seeking || Math.abs(videoPlayer.currentTime-result.video_time)>0.8){clearVideoOverlay();return}
  const rect=videoCanvas.getBoundingClientRect();if(!rect.width||!rect.height)return;
  const dpr=devicePixelRatio||1;videoCanvas.width=Math.round(rect.width*dpr);videoCanvas.height=Math.round(rect.height*dpr);
  const ctx=videoCanvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,rect.width,rect.height);
  const fw=result.frame_width,fh=result.frame_height,scale=Math.min(rect.width/fw,rect.height/fh);
  const ox=(rect.width-fw*scale)/2,oy=(rect.height-fh*scale)/2;ctx.font='600 13px sans-serif';
  for(const d of result.original.detections||[]){
    if(!Array.isArray(d.box)||d.box.length!==4)continue;
    const [x1,y1,x2,y2]=d.box,x=ox+x1*scale,y=oy+y1*scale,w=(x2-x1)*scale,h=(y2-y1)*scale;
    if(w<=0||h<=0)continue;
    const color=d.status==='classified'?'#28c850':'#ffb428';ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.strokeRect(x,y,w,h);
    const label=d.status==='classified'?`${d.class_name} ${Math.round(d.confidence)}%`:'Unknown';
    const tw=ctx.measureText(label).width+12,lx=Math.max(ox,Math.min(x,ox+fw*scale-tw)),ly=y>=24?y-22:y+2;
    ctx.fillStyle=color;ctx.fillRect(lx,ly,tw,20);ctx.fillStyle='#0b1912';ctx.fillText(label,lx+6,ly+14);
  }
  videoCanvas.classList.remove('hidden');
}
// Định dạng nhãn và confidence của frame.
function videoPredictionLabel(p){return !p?'Đang chờ phân loại':p.status==='no_detection'?'Không phát hiện':p.status==='classified'?`${p.class_name} · ${p.confidence.toFixed(1)}%`:'Unknown'}
// Cập nhật số frame đã lấy và đã phân loại.
function updateVideoProgress(){
  if(!videoSession)return;
  const waiting=Math.max(0,videoSampled-videoClassified-videoFailed);
  $('#video-status').textContent=`Đã cắt ${videoCaptured} frame · Đã phân loại ${videoClassified}${waiting?` · Chờ xử lý ${waiting}`:''}${videoFailed?` · Lỗi ${videoFailed}`:''}`;
}
// Cập nhật danh sách frame video lấy mẫu.
function renderVideoFrameList(){
  const list=$('#video-frame-list');if(!videoFrames.length){list.innerHTML='<p class="hint">Chưa có frame.</p>';return}
  const frames=videoSelected&&!videoFrames.includes(videoSelected)?[videoSelected,...videoFrames]:videoFrames;
  list.innerHTML=frames.map((f,i)=>`<button class="live-frame-thumb ${videoSelected===f?'selected':''}" data-index="${i}" ${f.original_image?'':'disabled'}>${f.original_image?`<img src="${f.original_image}" alt="">`:'<span class="video-frame-loading">Đang cắt frame...</span>'}<span>${videoTime(f.video_time)}</span><strong>${escapeHTML(f.error?'Không phân loại được':videoPredictionLabel(f.original))}</strong></button>`).join('');
  $$('.live-frame-thumb',list).forEach(button=>button.addEventListener('click',()=>{videoSelected=frames[Number(button.dataset.index)];$('#video-follow').disabled=false;$('#video-selection').textContent=`Đang xem frame ${videoTime(videoSelected.video_time)}`;renderVideoFrameList();showVideoFrame(videoSelected)}));
}
// Hiển thị frame được chọn cùng kết quả phân loại.
function showVideoFrame(frame){
  if(!frame?.original_image)return;
  $('#video-frame-empty').classList.add('hidden');$('#video-frame-preview').classList.remove('hidden');
  $('#video-frame-original').src=frame.original_image;
  $('#video-original-label').textContent=videoPredictionLabel(frame.original);
  $('#video-timing').textContent=frame.original?`${videoTime(frame.video_time)} · ${Math.round(frame.original.inference_ms||0)} ms`:`${videoTime(frame.video_time)} · Đang chờ phân loại`;
  $('#video-snapshot').href=frame.original_image;$('#video-snapshot').classList.remove('disabled');
  $('#video-classify-frame').disabled=!videoSession||videoManualBusy||!frame.original;
  showVideoFiltered(frame);
}
// Xem trước frame với bộ lọc hiện tại.
function showVideoFiltered(frame){
  clearTimeout(videoEditTimer);const revision=++videoEditRevision,signature=JSON.stringify(configs.video);
  const edited=frame.editedResult?.signature===signature?frame.editedResult:null;
  if(edited){$('#video-frame-processed').src=edited.image;$('#video-processed-label').textContent=videoPredictionLabel(edited.prediction);$('#video-snapshot').href=edited.image;return}
  $('#video-processed-label').textContent='Chưa phân loại';
  if(frame.filterSignature===signature){$('#video-frame-processed').src=frame.processed_image;$('#video-snapshot').href=frame.processed_image;return}
  $('#video-processed-label').textContent='Đang áp dụng filter...';
  videoEditTimer=setTimeout(async()=>{
    try{
      const blob=await (await fetch(frame.original_raw)).blob(),form=new FormData();
      form.append('file',blob,'frame.png');form.append('config',signature);form.append('mode','process');form.append('fixed_canvas','true');form.append('context','video');
      const result=await request('/api/image',{method:'POST',body:form});
      if(revision!==videoEditRevision)return;
      frame.filterSignature=signature;frame.processed_image=result.processed;
      $('#video-frame-processed').src=result.processed;$('#video-processed-label').textContent='Chưa phân loại';$('#video-snapshot').href=result.processed;
    }catch(e){if(revision===videoEditRevision){$('#video-processed-label').textContent='Không áp dụng được filter';toast(e.message,true)}}
  },200);
}
// Cập nhật preview khi filter video thay đổi.
function videoFilterChanged(){const frame=videoSelected||videoFrames[0];if(frame?.original_raw)showVideoFiltered(frame)}
$('#video-classify-frame').addEventListener('click',async()=>{
  const frame=videoSelected||videoFrames[0];if(!frame?.original||!videoSession||videoManualBusy)return;
  videoSelected=frame;$('#video-follow').disabled=false;$('#video-selection').textContent=`Đang xem frame ${videoTime(frame.video_time)}`;renderVideoFrameList();
  const signature=JSON.stringify(configs.video),generation=videoGeneration,id=videoSession;
  videoManualBusy=true;$('#video-classify-frame').disabled=true;$('#video-classify-frame').textContent='Đang phân loại...';
  try{
    const form=new FormData();form.append('config',signature);form.append('file',await (await fetch(frame.original_raw)).blob(),'frame.png');
    const result=await request(`/api/video-session/${id}/frame/${frame.frame_seq}/processed`,{method:'POST',body:form});
    if(generation!==videoGeneration)return;
    frame.editedResult={...result,signature};if(videoSelected===frame)showVideoFrame(frame);
    window.WildTrackAnalytics?.refresh('video');
  }catch(e){if(generation===videoGeneration)toast(e.message,true)}
  finally{videoManualBusy=false;$('#video-classify-frame').textContent='Phân loại frame đã chỉnh';$('#video-classify-frame').disabled=!videoSession||!(videoSelected||videoFrames[0])?.original}
});
$('#video-follow').addEventListener('click',()=>{videoSelected=null;$('#video-follow').disabled=true;$('#video-selection').textContent='Đang theo dõi frame mới';renderVideoFrameList();if(videoFrames.length)showVideoFrame(videoFrames[0])});
$('#video-scroll-prev').addEventListener('click',()=>$('#video-frame-list').scrollBy({left:-310,behavior:'smooth'}));
$('#video-scroll-next').addEventListener('click',()=>$('#video-frame-list').scrollBy({left:310,behavior:'smooth'}));

// Dừng lấy mẫu và đóng phiên phân tích video.
function stopVideoPlayback(){
  const id=videoSession;videoSession=null;++videoGeneration;videoBusy=false;
  videoCaptureBusy=false;videoCaptureQueue=[];videoInferenceQueue=[];
  for(const frame of videoFrames){if(!frame.original)frame.error=true}
  renderVideoFrameList();
  videoPlayer.pause();clearVideoOverlay();$('#video-live-label').classList.add('hidden');$('#stop-video').disabled=true;$('#video-classify-frame').disabled=true;$('#start-video').disabled=!videoFile;
  $('#video-model').disabled=false;if(id){$('#video-status').textContent='Đã dừng';fetch(`/api/video-session/${id}/stop`,{method:'POST',keepalive:true}).catch(()=>{});window.WildTrackAnalytics?.refresh('video')}
}
window.addEventListener('pagehide',()=>{if(videoSession)fetch(`/api/video-session/${videoSession}/stop`,{method:'POST',keepalive:true}).catch(()=>{})});
$('#stop-video').addEventListener('click',stopVideoPlayback);
$('#video-input').addEventListener('change',e=>{
  stopVideoPlayback();videoFile=e.target.files[0];if(!videoFile)return;
  for(const frame of videoFrames){if(frame.snapshotUrl)URL.revokeObjectURL(frame.snapshotUrl)}
  if(videoObjectUrl)URL.revokeObjectURL(videoObjectUrl);videoObjectUrl=URL.createObjectURL(videoFile);
  videoPlayer.src=videoObjectUrl;videoPlayer.classList.remove('hidden');$('#video-empty').classList.add('hidden');
  $('#video-file-name').textContent=videoFile.name;$('#start-video').disabled=false;
  videoFrames=[];videoSelected=null;renderVideoFrameList();$('#video-frame-preview').classList.add('hidden');$('#video-frame-empty').classList.remove('hidden');
  $('#video-follow').disabled=true;$('#video-snapshot').classList.add('disabled');$('#video-status').textContent='Sẵn sàng phân tích';
  window.WildTrackAnalytics?.clearCurrent('video');
  $('#start-video').click();
});
$('#start-video').addEventListener('click',async()=>{
  if(!videoFile||videoSession)return;
  const generation=++videoGeneration;$('#start-video').disabled=true;$('#video-status').textContent='Đang chuẩn bị model...';
  try{
    const result=await request('/api/video-session',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:videoFile.name,model:$('#video-model').value})});
    if(generation!==videoGeneration){fetch(`/api/video-session/${result.id}/stop`,{method:'POST'}).catch(()=>{});return}
    videoSession=result.id;$('#stop-video').disabled=false;$('#video-model').disabled=true;window.WildTrackAnalytics?.useRun('video',result.analysis_run_id);
    if(videoPlayer.ended)videoPlayer.currentTime=0;
    videoDecoder=document.createElement('video');videoDecoder.preload='auto';videoDecoder.src=videoObjectUrl;
    videoRetryDecoder=document.createElement('video');videoRetryDecoder.preload='auto';videoRetryDecoder.src=videoObjectUrl;
    for(const frame of videoFrames){if(frame.snapshotUrl)URL.revokeObjectURL(frame.snapshotUrl)}
    videoFrames=[];videoSelected=null;renderVideoFrameList();$('#video-frame-preview').classList.add('hidden');$('#video-frame-empty').classList.remove('hidden');$('#video-follow').disabled=true;
    videoSampled=0;videoCaptured=0;videoClassified=0;videoFailed=0;videoLastLabelTime=-1;videoNextSecond=Math.ceil(videoPlayer.currentTime);
    $('#video-status').textContent='Đang lấy frame...';
    try{await videoPlayer.play()}catch{$('#video-status').textContent='Bấm phát video để bắt đầu phân tích.'}
    enqueueVideoSeconds();
  }catch(e){if(generation===videoGeneration){$('#start-video').disabled=false;$('#video-status').textContent=e.message;toast(e.message,true)}}
});
// Chờ sự kiện trình phát và xử lý timeout.
function waitVideoEvent(element,event){return new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>finish(new Error('Không đọc được frame video.')),10000);
  // Kết thúc chờ sự kiện và dọn bộ đếm.
  function finish(error){clearTimeout(timer);element.removeEventListener(event,success);element.removeEventListener('error',failure);error?reject(error):resolve()}
  // Hoàn tất thao tác sau khi sự kiện video xuất hiện.
  function success(){finish()}function failure(){finish(new Error('Không đọc được frame video.'))}
  element.addEventListener(event,success,{once:true});element.addEventListener('error',failure,{once:true});
})}
// Cắt frame tại thời điểm được yêu cầu.
async function captureVideoSecond(decoder,second){
  if(decoder.readyState<1)await waitVideoEvent(decoder,'loadedmetadata');
  const target=Math.min(second,Math.max(0,decoder.duration-.001));
  if(Math.abs(decoder.currentTime-target)>.001){const ready=waitVideoEvent(decoder,'seeked');decoder.currentTime=target;await ready}
  if(decoder.readyState<2)await waitVideoEvent(decoder,'loadeddata');
  const canvas=document.createElement('canvas');canvas.width=decoder.videoWidth;canvas.height=decoder.videoHeight;
  canvas.getContext('2d').drawImage(decoder,0,0);
  const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.88));
  if(!blob)throw new Error('Không đọc được frame video.');return blob;
}
// Đưa các mốc giây cần lấy mẫu vào hàng chờ.
function enqueueVideoSeconds(){
  if(!videoSession||videoPlayer.seeking||!Number.isFinite(videoPlayer.duration))return;
  const last=Math.min(Math.floor(videoPlayer.currentTime),Math.ceil(videoPlayer.duration)-1);
  while(videoNextSecond<=last){
    const item={video_time:videoNextSecond++,seekRevision:videoSeekRevision,original:null,original_image:null};
    videoFrames.unshift(item);videoCaptureQueue.push(item);videoSampled++;
    if(videoFrames.length>12){const removed=videoFrames.pop();if(removed!==videoSelected){if(removed.snapshotUrl)URL.revokeObjectURL(removed.snapshotUrl);removed.snapshotUrl=null;removed.blob=null}}
  }
  renderVideoFrameList();updateVideoProgress();captureQueuedVideoFrames();
}
// Lấy lần lượt các frame đang chờ.
async function captureQueuedVideoFrames(){
  if(videoCaptureBusy||!videoSession)return;videoCaptureBusy=true;const generation=videoGeneration,decoder=videoDecoder;
  try{
    while(videoCaptureQueue.length&&generation===videoGeneration){
      const item=videoCaptureQueue.shift();
      try{
        const blob=await captureVideoSecond(decoder,item.video_time);if(generation!==videoGeneration)return;
        if(videoFrames.includes(item)||videoSelected===item){item.blob=blob;item.snapshotUrl=URL.createObjectURL(blob);item.original_raw=item.snapshotUrl;item.original_image=item.snapshotUrl;item.processed_image=item.snapshotUrl;item.filterSignature=JSON.stringify(defaults)}
        videoCaptured++;videoInferenceQueue.push(item);renderVideoFrameList();updateVideoProgress();if(!videoSelected&&videoFrames[0]===item)showVideoFrame(item);classifyQueuedVideoFrames();
      }catch(e){if(generation!==videoGeneration)return;item.error=true;videoFailed++;renderVideoFrameList();updateVideoProgress()}
    }
  }finally{if(generation===videoGeneration)videoCaptureBusy=false}
}
// Gửi lần lượt frame đến API để phân loại.
async function classifyQueuedVideoFrames(){
  if(!videoSession||videoBusy||!videoInferenceQueue.length)return;
  const generation=videoGeneration,id=videoSession,item=videoPlayer.paused?videoInferenceQueue.shift():videoInferenceQueue.pop(),decoder=videoRetryDecoder;videoBusy=true;
  try{
    const blob=item.blob||await captureVideoSecond(decoder,item.video_time);if(generation!==videoGeneration)return;
    const signature=JSON.stringify(configs.video),form=new FormData();form.append('file',blob,'frame.jpg');form.append('position',String(item.video_time));form.append('config',signature);
    const frame=await request(`/api/video-session/${id}/frame`,{method:'POST',body:form});if(generation!==videoGeneration)return;
    if(item.snapshotUrl)URL.revokeObjectURL(item.snapshotUrl);item.snapshotUrl=null;item.blob=null;
    Object.assign(item,frame,{filterSignature:signature});videoClassified++;renderVideoFrameList();
    if(videoSelected===item||(!videoSelected&&videoFrames[0]===item))showVideoFrame(item);
    if(item.seekRevision===videoSeekRevision&&item.video_time>=videoLastLabelTime){videoLastLabelTime=item.video_time;videoOverlayResult=item;drawVideoOverlay();$('#video-live-label').textContent=`Frame ${videoTime(item.video_time)} · ${videoPredictionLabel(item.original)}`;$('#video-live-label').classList.remove('hidden')}
    updateVideoProgress();window.WildTrackAnalytics?.refresh('video');
  }catch(e){if(generation===videoGeneration){item.error=true;videoFailed++;renderVideoFrameList();updateVideoProgress();toast(e.message,true)}}
  finally{if(generation===videoGeneration){videoBusy=false;classifyQueuedVideoFrames()}}
}
videoPlayer.addEventListener('playing',()=>{if(videoSession)enqueueVideoSeconds()});
videoPlayer.addEventListener('ended',()=>{if(videoSession)enqueueVideoSeconds();clearVideoOverlay();classifyQueuedVideoFrames()});
videoPlayer.addEventListener('seeking',()=>{videoSeekRevision++;videoLastLabelTime=-1;clearVideoOverlay();$('#video-live-label').classList.add('hidden')});
videoPlayer.addEventListener('seeked',()=>{videoNextSecond=Math.ceil(videoPlayer.currentTime);if(videoSession&&!videoPlayer.paused)enqueueVideoSeconds()});
videoPlayer.addEventListener('timeupdate',()=>{if(videoSession&&!videoPlayer.seeking&&!videoPlayer.paused)enqueueVideoSeconds();if(videoOverlayResult)drawVideoOverlay()});
window.addEventListener('resize',()=>{if(videoOverlayResult)drawVideoOverlay()});
