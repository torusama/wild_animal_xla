let liveId=null, livePending=false, liveGeneration=0, livePollTimer=null, livePollFailures=0;
let liveConfigTimer=null, liveConfigBusy=false, liveConfigDirty=false, liveRevision=0;
let liveFrames=[], liveLastSeq=null, liveSelected=null, liveEdited=null, liveEditTimer=null, liveEditAbort=null, liveEditRevision=0, liveEditClassifying=false;
let youtubePlayer=null, youtubeApiPromise=null, youtubeSyncTimer=null, youtubeInitialSync=false, youtubeLiveConfirmed=false, youtubeEmbedError=false;
let liveSourceType=null, liveViewMode='auto', liveLastOverlayResult=null;
const liveFramesLimit=12;
$('#live-scroll-prev').addEventListener('click',()=>$('#live-frame-list').scrollBy({left:-310,behavior:'smooth'}));
$('#live-scroll-next').addEventListener('click',()=>$('#live-frame-list').scrollBy({left:310,behavior:'smooth'}));

// Yêu cầu nạp trước model cho livestream.
function warmupLiveModel(){
  const model=$('#live-model')?.value;
  if(!model)return;
  fetch('/api/live/warmup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model})}).catch(()=>{});
}
$('#live-model').addEventListener('change',warmupLiveModel);

// Xóa các khung nhận diện trên video YouTube.
function clearYoutubeOverlay(){
  liveLastOverlayResult=null;
  const canvas=$('#live-youtube-overlay');
  if(!canvas)return;
  const ctx=canvas.getContext('2d');
  if(ctx)ctx.clearRect(0,0,canvas.width,canvas.height);
  canvas.classList.add('hidden');
}

// Vẽ box khi kết quả còn khớp thời điểm phát.
function drawYoutubeOverlay(result){
  const canvas=$('#live-youtube-overlay'),player=$('#live-youtube-player');
  if(!canvas||!player||player.classList.contains('hidden')){clearYoutubeOverlay();return}
  const detections=result?.original?.detections;
  if(!detections||!detections.length){clearYoutubeOverlay();return}
  liveLastOverlayResult=result;
  canvas.classList.remove('hidden');
  const rect=canvas.getBoundingClientRect();
  if(!rect.width||!rect.height)return;
  const dpr=window.devicePixelRatio||1;
  const cw=Math.round(rect.width*dpr),ch=Math.round(rect.height*dpr);
  if(canvas.width!==cw||canvas.height!==ch){canvas.width=cw;canvas.height=ch}
  const ctx=canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,rect.width,rect.height);
  const fw=result.frame_width||1280,fh=result.frame_height||720;
  const containerAspect=rect.width/rect.height,videoAspect=fw/fh;
  let drawW=rect.width,drawH=rect.height,offsetX=0,offsetY=0;
  if(containerAspect>videoAspect){
    drawH=rect.height;drawW=drawH*videoAspect;offsetX=(rect.width-drawW)/2;
  }else{
    drawW=rect.width;drawH=drawW/videoAspect;offsetY=(rect.height-drawH)/2;
  }
  const sx=drawW/fw,sy=drawH/fh;
  ctx.font='600 13px "DM Sans",sans-serif';
  for(const d of detections){
    if(!Array.isArray(d.box)||d.box.length!==4)continue;
    const [bx1,by1,bx2,by2]=d.box;
    const x=offsetX+bx1*sx,y=offsetY+by1*sy,w=(bx2-bx1)*sx,h=(by2-by1)*sy;
    if(w<=0||h<=0)continue;
    const color=d.status==='classified'?'#28c850':'#ffb428';
    ctx.strokeStyle=color;ctx.lineWidth=2.5;
    ctx.strokeRect(x,y,w,h);
    const label=d.status==='classified'?`${d.class_name} ${Math.round(d.confidence)}%`:`${d.class_name}? ${Math.round(d.confidence)}%`;
    const padX=6,labelH=20,tw=ctx.measureText(label).width+padX*2;
    const lx=Math.max(offsetX,Math.min(x,offsetX+drawW-tw));
    const ly=y>=labelH+4?y-labelH-2:y+2;
    ctx.fillStyle=color;
    ctx.fillRect(lx,ly,tw,labelH);
    ctx.fillStyle='#0b1912';
    ctx.fillText(label,lx+padX,ly+14);
  }
}
window.addEventListener('resize',()=>{if(liveLastOverlayResult&&hasYoutubePlayer())drawYoutubeOverlay(liveLastOverlayResult)});

// Tách mã video từ URL YouTube.
function youtubeId(raw){
  try{const u=new URL(raw),host=u.hostname.toLowerCase();let id='';
    if(['youtu.be','www.youtu.be'].includes(host))id=u.pathname.split('/')[1];
    else if(['youtube.com','www.youtube.com','m.youtube.com','music.youtube.com'].includes(host))id=u.searchParams.get('v')||u.pathname.match(/^\/(?:live|embed)\/([^/]+)/)?.[1]||'';
    return /^[A-Za-z0-9_-]{11}$/.test(id)?id:null;
  }catch{return null}
}

// Nạp API trình phát YouTube khi cần.
function loadYoutubeApi(){
  if(window.YT?.Player)return Promise.resolve();
  if(youtubeApiPromise)return youtubeApiPromise;
  youtubeApiPromise=new Promise((resolve,reject)=>{
    const previous=window.onYouTubeIframeAPIReady;
    const timer=setTimeout(()=>reject(new Error('YouTube API timeout')),12000);
    window.onYouTubeIframeAPIReady=()=>{clearTimeout(timer);if(typeof previous==='function')previous();resolve()};
    const tag=document.createElement('script');tag.src='https://www.youtube.com/iframe_api';
    tag.onerror=()=>{clearTimeout(timer);reject(new Error('YouTube API unavailable'))};document.head.append(tag);
  }).catch(error=>{youtubeApiPromise=null;throw error});
  return youtubeApiPromise;
}
// Đưa trình phát đến vị trí trực tiếp của stream.
function goYoutubeLive(){
  if(!youtubeLiveConfirmed||!youtubePlayer||typeof youtubePlayer.getDuration!=='function')return false;
  try{const end=youtubePlayer.getDuration();if(!Number.isFinite(end)||end<=0)return false;
    youtubePlayer.seekTo(end,true);youtubePlayer.playVideo();return true;
  }catch{return false}
}
// Đồng bộ trình phát sau khi YouTube sẵn sàng.
function syncYoutubeWhenReady(generation){
  clearTimeout(youtubeSyncTimer);let attempts=0;
  // Kiểm tra trạng thái cần đồng bộ với giao diện.
  function check(){
    if(generation!==liveGeneration||!liveId||youtubeInitialSync)return;
    if(goYoutubeLive()){youtubeInitialSync=true;return}
    if(++attempts<20)youtubeSyncTimer=setTimeout(check,750);
  }
  check();
}
$('#live-go-live').addEventListener('click',()=>{if(!goYoutubeLive())toast('Chưa lấy được thời điểm live, thử lại sau vài giây.',true)});

// Hủy trình phát YouTube và bộ đếm liên quan.
function disposeYoutubePlayer(){
  const old=$('#live-youtube-player');
  if(!old)return;
  const container=old.parentNode;
  if(youtubePlayer&&typeof youtubePlayer.destroy==='function'){
    try{youtubePlayer.destroy()}catch{}
  }
  if(old.isConnected)old.remove();
  youtubePlayer=null;
  const frame=document.createElement('iframe');
  frame.id='live-youtube-player';frame.className='hidden';frame.title='Video YouTube';
  frame.setAttribute('allow','autoplay; encrypted-media; picture-in-picture');frame.setAttribute('allowfullscreen','');
  container.insertBefore(frame,$('#live-youtube-overlay')||$('#live-source-video'));
}

// Đưa giao diện trình phát về trạng thái ban đầu.
function resetPlayer(){
  clearTimeout(youtubeSyncTimer);disposeYoutubePlayer();clearYoutubeOverlay();
  youtubeInitialSync=false;youtubeLiveConfirmed=false;youtubeEmbedError=false;liveSourceType=null;liveViewMode='auto';
  $('#live-go-live').disabled=true;$('#live-go-live').classList.add('hidden');
  const video=$('#live-source-video');video.removeAttribute('src');video.classList.add('hidden');
  const sw=$('#live-preview-switch');sw.textContent='Xem luồng trong app';sw.classList.add('hidden');
  $('#live-player-empty').classList.remove('hidden');
}

// Kiểm tra trình phát YouTube có đang hoạt động.
function hasYoutubePlayer(){
  const player=$('#live-youtube-player');
  return !player.classList.contains('hidden') && !!player.getAttribute('src') && player.getAttribute('src')!=='about:blank';
}

// Hiển thị lỗi kết nối hoặc đọc livestream.
function showLiveError(message,sourceType=null){
  const id=liveId;liveId=null;livePending=false;
  clearTimeout(livePollTimer);clearTimeout(liveConfigTimer);liveConfigDirty=false;
  liveButtons(false);
  if(hasYoutubePlayer()){
    $('#live-stop').disabled=false;
    $('#live-player-hint').textContent='Video vẫn có thể xem; phần phân tích bị lỗi: '+message;
    $('#live-go-live').disabled=true;$('#live-go-live').classList.add('hidden');
  }else resetPlayer();
  $('#live-status').textContent=message;
  if(!liveSelected)clearLiveFrame();
  if(id)request(`/api/live/${id}/stop`,{method:'POST'}).catch(()=>{});
}
// Chọn cách hiển thị preview theo loại nguồn.
function showSourcePreview(){
  if(!liveId)return;
  liveViewMode='preview';
  clearTimeout(youtubeSyncTimer);disposeYoutubePlayer();clearYoutubeOverlay();youtubeInitialSync=false;$('#live-go-live').disabled=true;$('#live-go-live').classList.add('hidden');
  const video=$('#live-source-video');video.src=`/api/live/${liveId}/preview`;video.classList.remove('hidden');
  $('#live-player-empty').classList.add('hidden');
  const sw=$('#live-preview-switch');
  if(youtubeId($('#live-url').value.trim())&&!youtubeEmbedError){sw.textContent='Xem video YouTube';sw.classList.remove('hidden')}
  else sw.classList.add('hidden');
  $('#live-player-hint').textContent='Video trực tiếp với khung nhận diện theo từng frame; kích thước giữ nguyên theo khung gốc. Luồng trong app không có âm thanh.';
}
// Mở trình phát phù hợp với URL đã chọn.
function startPlayer(url){
  const id=youtubeId(url);
  if(!id){showSourcePreview();return}
  liveViewMode='youtube';
  $('#live-player-empty').classList.add('hidden');
  const video=$('#live-source-video');video.removeAttribute('src');video.classList.add('hidden');
  clearYoutubeOverlay();
  const player=$('#live-youtube-player'),generation=liveGeneration;
  player.src=`https://www.youtube-nocookie.com/embed/${id}?autoplay=1&mute=1&playsinline=1&enablejsapi=1&origin=${encodeURIComponent(location.origin)}`;player.classList.remove('hidden');
  const sw=$('#live-preview-switch');sw.textContent='Xem luồng trong app';sw.classList.remove('hidden');
  $('#live-player-hint').textContent='Đang phát video YouTube; đang kết nối luồng phân tích frame và khung nhận diện.';
  $('#live-go-live').classList.remove('hidden');$('#live-go-live').disabled=true;
  loadYoutubeApi().then(()=>{
    if(generation!==liveGeneration||(!liveId&&!livePending)||!player.isConnected||player.classList.contains('hidden'))return;
    youtubePlayer=new YT.Player(player,{events:{onReady:()=>{if(generation!==liveGeneration||!player.isConnected)return;if(youtubeLiveConfirmed&&liveSourceType!=='recorded'){$('#live-go-live').disabled=false;syncYoutubeWhenReady(generation)}},onStateChange:event=>{if(generation===liveGeneration&&player.isConnected&&event.data===YT.PlayerState.PLAYING&&youtubeLiveConfirmed&&liveSourceType!=='recorded'&&!youtubeInitialSync)syncYoutubeWhenReady(generation)},onError:()=>{if(generation!==liveGeneration||!player.isConnected||player.classList.contains('hidden'))return;youtubeEmbedError=true;if(liveId&&youtubeLiveConfirmed){showSourcePreview();$('#live-player-hint').textContent='YouTube không cho nhúng video này; đang xem luồng trong app.'}else $('#live-player-hint').textContent='YouTube không phát được video nhúng; đang kiểm tra nguồn.'}}});
  }).catch(()=>{if(generation===liveGeneration)$('#live-player-hint').textContent='Không điều khiển được video YouTube. Bấm Trực tiếp trong video hoặc chọn “Xem luồng trong app”.'});
}
$('#live-preview-switch').addEventListener('click',()=>{
  if(!liveId)return;
  if(hasYoutubePlayer())showSourcePreview();
  else startPlayer($('#live-url').value.trim());
});

// Xóa frame và kết quả livestream đang hiển thị.
function clearLiveFrame(){
  $('#live-preview').classList.add('hidden');$('#live-empty').classList.remove('hidden');$('#live-results').classList.add('hidden');
  $('#live-snapshot').classList.add('disabled');$('#live-snapshot').removeAttribute('href');$('#live-timing').textContent='Chưa có dữ liệu';
}
// Cập nhật trạng thái các nút khi stream chạy hoặc dừng.
function liveButtons(running){
  $('#live-start').disabled=running;$('#live-stop').disabled=!running;$('#live-model').disabled=running;$('#live-url').disabled=running;
}
// Hủy kết quả chỉnh frame đã không còn hợp lệ.
function invalidateLiveEdit(){
  ++liveEditRevision;clearTimeout(liveEditTimer);liveEditTimer=null;if(liveEditAbort)liveEditAbort.abort();liveEditAbort=null;liveEditClassifying=false;liveEdited=null;
  $('#live-classify-selected').disabled=!liveSelected;$('#live-classify-selected').textContent='Phân loại frame đã chỉnh';
}
// Dừng phiên livestream và cập nhật giao diện.
function stopLive(){
  if(!liveId && !livePending && !hasYoutubePlayer())return;
  ++liveGeneration;++liveRevision;clearTimeout(livePollTimer);clearTimeout(liveConfigTimer);
  livePollFailures=0;
  const id=liveId;liveId=null;livePending=false;liveConfigDirty=false;
  liveButtons(false);resetPlayer();$('#live-status').textContent='Đã dừng';
  if(!liveSelected)clearLiveFrame();
  if(id)request(`/api/live/${id}/stop`,{method:'POST'}).catch(()=>{});
}
$('#live-stop').addEventListener('click',stopLive);
$('#live-start').addEventListener('click',async()=>{
  const url=$('#live-url').value.trim();if(!url){toast('Nhập đường dẫn stream trước.',true);return}
  window.WildTrackAnalytics?.clearCurrent('live');
  const generation=++liveGeneration;
  livePollFailures=0;
  const initialConfig=JSON.stringify($('#live-filter-mode').checked?configs.live:defaults);
  liveFrames=[];liveLastSeq=null;liveSelected=null;invalidateLiveEdit();renderFrameList();clearLiveFrame();resetPlayer();
  livePending=true;liveButtons(true);$('#live-follow').disabled=true;$('#live-classify-selected').disabled=true;
  $('#live-selection').textContent='Đang theo dõi frame mới';$('#live-status').textContent='Đang tải model và kết nối...';
  if(youtubeId(url))startPlayer(url);
  try{
    const response=await request('/api/live',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url,model:$('#live-model').value,config:initialConfig})});
    if(generation!==liveGeneration){request(`/api/live/${response.id}/stop`,{method:'POST'}).catch(()=>{});return}
    liveId=response.id;window.WildTrackAnalytics?.useRun('live',response.analysis_run_id);livePending=false;if(!youtubeId(url))startPlayer(url);
    if(initialConfig!==JSON.stringify($('#live-filter-mode').checked?configs.live:defaults))scheduleLiveConfig();
    pollLive(generation);
  }catch(e){if(generation!==liveGeneration)return;showLiveError(e.message);toast(e.message,true)}
});

// Lấy trạng thái và frame mới của phiên livestream.
async function pollLive(generation){
  if(generation!==liveGeneration || !liveId)return;
  const id=liveId,revision=liveRevision;
  try{
    let position=null;
    try{if(youtubePlayer&&typeof youtubePlayer.getCurrentTime==='function'){const current=youtubePlayer.getCurrentTime();if(Number.isFinite(current)&&current>=0)position=current}}catch{}
    if(position===null&&liveSourceType==='recorded')position=0;
    const query=position===null?'':`?position=${encodeURIComponent(position)}`;
    let data;
    try{data=await request(`/api/live/${id}${query}`)}
    catch(e){
      if(generation!==liveGeneration||id!==liveId)return;
      if(e instanceof TypeError&&livePollFailures<4){
        const delay=Math.min(1000*2**livePollFailures,8000);
        livePollFailures++;
        $('#live-status').textContent=`Mất kết nối tạm thời, đang thử lại (${livePollFailures}/4)...`;
        livePollTimer=setTimeout(()=>pollLive(generation),delay);
        return;
      }
      throw e;
    }
    if(generation!==liveGeneration || id!==liveId)return;
    livePollFailures=0;
    if(data.source_type)liveSourceType=data.source_type;
    const isDetect=$('#live-model').value==='wildtrack';
    let statusText;
    if(data.state==='error')statusText=data.error;
    else if(data.state==='connecting')statusText=data.model_ready?'Đang kết nối luồng video...':'Đang kết nối luồng video & tải model...';
    else if(data.state==='reconnecting')statusText='Mất kết nối, đang thử lại...';
    else if(data.state==='live'&&!data.result)statusText=data.model_ready?'Đã nhận luồng video, đang phân tích frame đầu tiên...':'Đã nhận luồng video, đang tải model nhận diện...';
    else if(data.state==='live')statusText=isDetect?'Đang phát video có khung nhận diện':'Đang nhận frame trực tiếp';
    else if(data.state==='recorded'&&!data.result)statusText=data.model_ready?'Đã mở video, đang lấy frame đầu tiên...':'Đã mở video, đang tải model nhận diện...';
    else if(data.state==='recorded')statusText='Đang phân tích video đã ghi';
    else if(data.state==='stopped')statusText='Đã dừng';
    else statusText='Đang chờ stream...';
    $('#live-status').textContent=data.storage_error||statusText;
    if(data.state==='error'){showLiveError(data.error||'Không phân tích được stream.',data.source_type);return}
    if(data.state==='stopped'){liveId=null;liveButtons(false);resetPlayer();if(!liveSelected)clearLiveFrame();return}
    if(data.source_type==='recorded'&&hasYoutubePlayer()){
      $('#live-go-live').disabled=true;$('#live-go-live').classList.add('hidden');
      $('#live-player-hint').textContent='Video đã ghi: khung nhận diện được vẽ đè trực tiếp lên video và cập nhật theo thời gian thực.';
    }
    if(data.state==='live'&&!youtubeLiveConfirmed&&hasYoutubePlayer()){
      youtubeLiveConfirmed=true;
      if(youtubeEmbedError){
        showSourcePreview();
        $('#live-player-hint').textContent='YouTube không cho nhúng video này; đang xem luồng trong app.';
      }else if(isDetect&&liveViewMode!=='youtube'){
        showSourcePreview();
      }else if(youtubePlayer){
        $('#live-go-live').disabled=false;syncYoutubeWhenReady(generation);
      }
    }
    if(data.state!=='live'&&data.state!=='recorded'){
      clearYoutubeOverlay();
      if(!liveSelected)clearLiveFrame();
    }else if(data.result&&!liveConfigDirty&&!liveConfigBusy&&revision===liveRevision){
      if(data.result.frame_seq!==liveLastSeq){
        liveLastSeq=data.result.frame_seq;
        liveFrames.unshift(data.result);
        liveFrames.length=Math.min(liveFrames.length,liveFramesLimit);
        renderFrameList();
      }
      const recordedDrift=data.source_type==='recorded'&&position!==null&&data.result.video_time!=null?Math.abs(data.result.video_time-position):0;
      if(recordedDrift>12){
        clearYoutubeOverlay();
        if(!liveSelected)clearLiveFrame();
        $('#live-status').textContent='Đang lấy frame tại thời điểm mới...';
      }else{
        if(hasYoutubePlayer())drawYoutubeOverlay(data.result);
        if(!liveSelected)renderLive(data.result);
      }
    }
    const nextPollMs=(!data.result||data.state==='connecting'||data.state==='reconnecting')?250:400;
    livePollTimer=setTimeout(()=>pollLive(generation),nextPollMs);
  }catch(e){
    if(generation!==liveGeneration)return;
    const message=e instanceof TypeError
      ?'Mất kết nối với ứng dụng sau nhiều lần thử. Kiểm tra server rồi bấm Bắt đầu lại.'
      :e.message||'Không đọc được trạng thái phân tích.';
    showLiveError(message);toast(message,true);
  }
}

// Định dạng thời điểm của frame để hiển thị.
function frameTime(frame){if(frame.video_time!=null){const seconds=Math.max(0,Math.floor(frame.video_time)),h=Math.floor(seconds/3600),m=Math.floor(seconds/60)%60,s=seconds%60;return (h?`${h}:`:'')+`${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`}return frame.captured_at?new Date(frame.captured_at*1000).toLocaleTimeString('vi-VN'):'Vừa nhận'}
// Cập nhật danh sách frame livestream gần nhất.
function renderFrameList(){
  const list=$('#live-frame-list');
  if(!liveFrames.length){list.innerHTML='<p class="hint">Chưa có frame.</p>';return}
  const frames=liveSelected&&!liveFrames.includes(liveSelected)?[liveSelected,...liveFrames]:liveFrames;
  list.innerHTML=frames.map((f,i)=>`<button class="live-frame-thumb ${liveSelected===f?'selected':''}" data-index="${i}" aria-label="Chọn frame ${escapeHTML(frameTime(f))}"><img src="${f.original_annotated||f.original_image}" alt=""><span>${escapeHTML(frameTime(f))}</span><strong>${escapeHTML(f.original.class_name)} · ${f.original.confidence.toFixed(1)}%</strong></button>`).join('');
  $$('.live-frame-thumb',list).forEach(button=>button.addEventListener('click',()=>selectLiveFrame(frames[Number(button.dataset.index)])));
}
// Giữ một frame để xem và chỉnh riêng.
function selectLiveFrame(frame){
  if(!frame)return;invalidateLiveEdit();liveSelected=frame;$('#live-follow').disabled=!liveId;
  $('#live-classify-selected').disabled=false;$('#live-selection').textContent=`Đang giữ frame ${frameTime(frame)} để chỉnh`;
  renderFrameList();renderLive(frame);scheduleSelectedPreview();
}
$('#live-follow').addEventListener('click',()=>{
  invalidateLiveEdit();liveSelected=null;$('#live-follow').disabled=true;$('#live-classify-selected').disabled=true;
  $('#live-selection').textContent='Đang theo dõi frame mới';renderFrameList();if(liveFrames.length)renderLive(liveFrames[0]);
});

// Hiển thị frame gốc, frame xử lý và dự đoán.
function renderLive(data){
  const expanded=$$('#live-predictions details').map(el=>el.open), selected=!!liveSelected;
  const compare=selected?!!liveEdited:$('#live-filter-mode').checked;
  const processed=selected&&liveEdited?(liveEdited.processed_annotated||liveEdited.processed):(data.processed_annotated||data.processed_image);
  const processedPrediction=selected?liveEdited?.predictions?.processed:data.processed;
  const original=data.original_annotated||data.original_image;
  if($('#live-original').src!==original)$('#live-original').src=original;
  if($('#live-processed').src!==processed)$('#live-processed').src=processed;
  $('#live-original-label').textContent=`${data.original.class_name} · ${data.original.confidence.toFixed(1)}%`;
  $('#live-processed-label').textContent=processedPrediction?`${processedPrediction.class_name} · ${processedPrediction.confidence.toFixed(1)}%`:'Ảnh đã chỉnh · chưa phân loại';
  $('#live-processed-panel').classList.toggle('hidden',!compare);$('#live-preview').classList.toggle('live-single',!compare);
  $('#live-empty').classList.add('hidden');$('#live-preview').classList.remove('hidden');$('#live-results').classList.remove('hidden');
  const resultsSub=$('#live-results-sub');
  if(resultsSub)resultsSub.textContent='detections' in data.original?'Phát hiện theo từng vùng; ảnh sau filter được phân loại lại, filter mạnh có thể làm giảm độ tin cậy.':'Model dự đoán một nhãn cho toàn frame; không xác định vị trí con vật.';
  $('#live-timing').textContent=`${selected?'Frame đã chọn':'Frame mới'} · ${data.processing_ms.toFixed(0)} ms${data.processed_fps!=null?` · ${data.processed_fps.toFixed(1)} frame/s`:''}`;
  $('#live-snapshot').href=compare?processed:original;$('#live-snapshot').classList.remove('disabled');
  const predictions=[['Frame gốc',data.original]];if(compare&&processedPrediction)predictions.push(['Frame đã xử lý',processedPrediction]);
  $('#live-predictions').innerHTML=`<div class="prediction-grid">${predictions.map(([label,p])=>`<div class="prediction-box"><span>${label} · Top 1</span><strong>${escapeHTML(p.class_name)}</strong><span>Độ tin cậy ${p.confidence.toFixed(1)}%</span><details class="control-group"><summary>Tất cả lớp</summary>${p.probabilities.map((v,i)=>`<div class="bar-row"><span class="bar-name">${escapeHTML(data.classes[i])}</span><span class="bar-track"><span class="bar-fill" style="display:block;width:${Math.max(0,Math.min(100,v*100))}%"></span></span><span>${(v*100).toFixed(1)}%</span></div>`).join('')}</details></div>`).join('')}</div>`;
  $$('#live-predictions details').forEach((el,i)=>{el.open=!!expanded[i]});
}

// Chờ thao tác chỉnh rồi cập nhật preview frame.
function scheduleSelectedPreview(){
  if(!liveSelected)return;
  ++liveEditRevision;
  if(liveEditClassifying&&liveEditAbort){liveEditAbort.abort();liveEditAbort=null;liveEditClassifying=false}
  liveEdited=liveEdited?{...liveEdited,predictions:{}}:{processed:liveSelected.original_image,predictions:{}};
  $('#live-classify-selected').disabled=false;$('#live-classify-selected').textContent='Phân loại frame đã chỉnh';
  renderLive(liveSelected);
  $('#live-processed-label').textContent='Đang cập nhật ảnh...';
  if(!liveEditTimer&&!liveEditAbort)liveEditTimer=setTimeout(()=>{liveEditTimer=null;processSelectedFrame(false)},100);
}
// Xử lý hoặc phân loại frame livestream được chọn.
async function processSelectedFrame(classify){
  if(!liveSelected)return;clearTimeout(liveEditTimer);liveEditTimer=null;if(liveEditAbort)liveEditAbort.abort();
  const controller=new AbortController(),frame=liveSelected,revision=liveEditRevision,config=JSON.stringify(configs.live);liveEditAbort=controller;liveEditClassifying=classify;
  if(classify){$('#live-classify-selected').disabled=true;$('#live-classify-selected').textContent='Đang phân loại...'}
  try{
    const form=new FormData();form.append('file',await (await fetch(frame.original_image)).blob(),'frame.jpg');
    if(controller.signal.aborted||frame!==liveSelected)return;
    form.append('config',config);form.append('mode',classify?'combined':'process');form.append('model',$('#live-model').value);form.append('fixed_canvas','true');form.append('context','live');
    const data=await request('/api/image',{method:'POST',body:form,signal:controller.signal});
    if(controller!==liveEditAbort||frame!==liveSelected||(classify&&revision!==liveEditRevision))return;liveEdited=data;renderLive(frame);
    if(revision!==liveEditRevision)$('#live-processed-label').textContent='Đang cập nhật ảnh...';
  }catch(e){if(e.name!=='AbortError'&&controller===liveEditAbort)toast(e.message,true)}
  finally{if(controller===liveEditAbort){liveEditAbort=null;liveEditClassifying=false;$('#live-classify-selected').disabled=!liveSelected;$('#live-classify-selected').textContent='Phân loại frame đã chỉnh';if(frame===liveSelected&&revision!==liveEditRevision&&!liveEditTimer)liveEditTimer=setTimeout(()=>{liveEditTimer=null;processSelectedFrame(false)},100)}}
}
$('#live-classify-selected').addEventListener('click',()=>processSelectedFrame(true));

// Cập nhật frame hoặc stream khi người dùng đổi filter.
function liveFilterChanged(){
  if(!liveSelected&&liveFrames.length)selectLiveFrame(liveFrames[0]);else if(liveSelected)scheduleSelectedPreview();
  if($('#live-filter-mode').checked)scheduleLiveConfig();
}
$('#live-filter-mode').addEventListener('change',()=>{
  $('#live-filter-hint').textContent=$('#live-filter-mode').checked?'Filter áp dụng cho các frame mới; frame đã chọn vẫn chỉnh riêng.':'Filter chỉ áp dụng lên frame đã chọn.';
  scheduleLiveConfig();
});
// Gom thay đổi filter trước khi gửi lên server.
function scheduleLiveConfig(){
  if(!liveId)return;++liveRevision;liveConfigDirty=true;clearTimeout(liveConfigTimer);liveConfigTimer=setTimeout(sendLiveConfig,250);
}
// Gửi cấu hình filter mới cho phiên livestream.
async function sendLiveConfig(){
  if(!liveId||liveConfigBusy||!liveConfigDirty)return;
  liveConfigBusy=true;liveConfigDirty=false;const id=liveId,config=JSON.stringify($('#live-filter-mode').checked?configs.live:defaults);
  try{await request(`/api/live/${id}/config`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({config})});if(id===liveId)++liveRevision}
  catch(e){if(id===liveId){stopLive();$('#live-status').textContent='Không cập nhật được bộ lọc';toast(e.message,true)}}
  finally{liveConfigBusy=false;if(liveConfigDirty&&liveId)sendLiveConfig()}
}
window.addEventListener('pagehide',()=>{if(liveId)fetch(`/api/live/${liveId}/stop`,{method:'POST',keepalive:true}).catch(()=>{})});
