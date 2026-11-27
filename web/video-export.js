// Export the complete video using the same server pipeline as image/live filters.
(() => {
  const panel = document.createElement('section');
  panel.className = 'card source-card';
  panel.style.cssText = 'display:block;margin-top:20px';
  panel.innerHTML = `<div class="panel-head"><div><div class="section-title">Xuất video so sánh</div><p class="hint">Áp dụng bộ lọc hiện tại lên toàn bộ video, ghép gốc / sau xử lý. MP4 xuất không có âm thanh.</p></div></div>
    <label class="check-row"><input id="video-export-classify" type="checkbox" checked> Phân loại hai nhánh và tổng hợp mỗi 5 giây</label>
    <p class="hint">AI lấy một mẫu mỗi 15 frame. Xuất và phân loại có thể chậm hơn thời lượng video.</p>
    <div class="image-actions"><button id="video-export-start" class="button primary">Xuất MP4</button><button id="video-export-cancel" class="button outline" disabled>Hủy xuất</button><a id="video-export-download" class="button outline disabled" download>Tải MP4</a><a id="video-export-json" class="button outline disabled" download="video-timeline.json">Tải timeline JSON</a></div>
    <p id="video-export-status" class="hint" role="status">Chọn video và điều chỉnh bộ lọc trước khi xuất.</p><div id="video-export-timeline" class="table-wrap"></div>`;
  $('#page-video').append(panel);
  let active = null, timer = null;
  const start = $('#video-export-start'), cancel = $('#video-export-cancel');
  const status = $('#video-export-status');
  // Đưa nút xuất video về trạng thái sẵn sàng.
  function done() { active = null; start.disabled = false; cancel.disabled = true; }
  // Theo dõi tiến độ và hiển thị kết quả xuất video.
  async function poll() {
    const id = active;
    if (!id) return;
    try {
      const job = await request(`/api/video/${id}`);
      if (id !== active) return;
      const p = job.progress || {};
      if (job.state === 'complete') {
        const link = $('#video-export-download');
        link.href = `/api/video/${id}/download`; link.classList.remove('disabled');
        const json = $('#video-export-json');
        json.href = 'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(job, null, 2));
        json.classList.remove('disabled');
        $('#video-export-timeline').innerHTML = tableHTML((p.timeline || []).map(row => ({
          'Từ (s)': row.start_seconds, 'Đến (s)': Math.min(row.end_seconds, p.duration),
          'Nhánh': row.branch === 'original' ? 'Gốc' : 'Sau filter', 'Nhãn': row.class_name,
          'Confidence (%)': row.confidence, 'Mẫu có nhãn': row.classified_frames,
          'Mẫu từ chối': row.abstained_frames
        })));
        status.textContent = `Đã xuất ${p.frames} frame · ${Number(p.duration).toFixed(1)} giây · không có âm thanh.`;
        window.WildTrackAnalytics?.useRun('video', job.analysis_run_id);
        done(); return;
      }
      if (job.state !== 'running') {
        status.textContent = job.state === 'cancelled' ? 'Đã hủy xuất.' : `Không xuất được: ${job.error || job.state}`;
        done(); return;
      }
      status.textContent = p.phase === 'loading_model' ? 'Đang nạp model...' : `Đang xuất: ${p.frames || 0} / ${p.total || '?'} frame`;
      timer = setTimeout(poll, 750);
    } catch (e) {
      // Preserve the job ID so the user can cancel if a status request fails.
      status.textContent = `Chưa lấy được tiến trình: ${e.message}. Đang thử lại...`;
      timer = setTimeout(poll, 2000);
    }
  }
  start.addEventListener('click', async () => {
    if (!videoFile) { toast('Chọn video trước khi xuất.', true); return; }
    // Capture settings at click time; later slider changes belong to a new export.
    const config = JSON.stringify(configs.video), file = videoFile;
    start.disabled = true; status.textContent = 'Đang gửi video...';
    for (const id of ['video-export-download', 'video-export-json']) {
      const link = $('#' + id); link.removeAttribute('href'); link.classList.add('disabled');
    }
    $('#video-export-timeline').textContent = '';
    try {
      // Pause sampled playback so both jobs do not compete for the model lock.
      stopVideoPlayback();
      const form = new FormData(); form.append('file', file);
      form.append('config', config); form.append('model', $('#video-model').value);
      form.append('classify', $('#video-export-classify').checked ? 'true' : 'false');
      form.append('stride', '15');
      form.append('window', '5');
      const job = await request('/api/video', {method: 'POST', body: form});
      active = job.id; cancel.disabled = false; poll();
    } catch (e) { status.textContent = `Không xuất được: ${e.message}`; done(); }
  });
  cancel.addEventListener('click', async () => {
    if (!active) return;
    try { await request(`/api/video/${active}/cancel`, {method: 'POST'}); status.textContent = 'Đang hủy...'; }
    catch (e) { toast(e.message, true); }
  });
  window.addEventListener('pagehide', () => {
    clearTimeout(timer);
    if (active) fetch(`/api/video/${active}/cancel`, {method: 'POST', keepalive: true}).catch(() => {});
  });
})();
