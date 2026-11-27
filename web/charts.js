/* ECharts adapter for WildTrack's existing data series; all values originate in the API. */
window.WildCharts=(()=>{
 const instances=new Map();
 const colors=['#24664d','#80b99e','#d59d4c','#7199a9'];
 const text='#476658',muted='#8da398',gridColor='#e8f0ea';
 const escape=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const title=axis=>typeof axis?.title==='object'?axis.title.text:axis?.title;
 const axis=(type,data,options={})=>({type,data,axisLine:{show:false},axisTick:{show:false},axisLabel:{color:text,fontSize:11,hideOverlap:true,margin:12,rotate:options.rotate||0},splitLine:{show:type!=='category',lineStyle:{color:gridColor,type:'dashed'}},min:options.range?.[0],max:options.range?.[1],name:title(options)||'',nameLocation:'middle',nameGap:options.nameGap||38,nameTextStyle:{color:muted,fontSize:11},...(options.inverse?{inverse:true}:{}),...(type==='category'?{axisLabel:{color:text,fontSize:11,hideOverlap:true,margin:12,rotate:options.rotate||0,interval:0}}:{})});
 // Chuyển dữ liệu biểu đồ sang cấu hình ECharts.
 function build(traces,layout,id){
  const w=document.getElementById(id)?.clientWidth||700;const mobile=w<500;
  const base={animationDuration:450,animationDurationUpdate:350,animationEasing:'cubicOut',backgroundColor:'transparent',color:colors,textStyle:{fontFamily:'Inter, Segoe UI, sans-serif'},tooltip:{trigger:'item',confine:true,backgroundColor:'#183f30',borderWidth:0,textStyle:{color:'#fff',fontSize:12},extraCssText:'border-radius:10px;box-shadow:0 8px 24px rgba(20,48,32,.18);max-width:260px;white-space:normal;'},legend:{bottom:4,left:'center',type:'scroll',itemWidth:12,itemHeight:9,itemGap:14,textStyle:{color:text,fontSize:11}},grid:{left:mobile?42:52,right:mobile?24:38,top:30,bottom:65,containLabel:true},series:[]};
  if(!traces.length){base.legend.show=false;base.graphic=[{type:'text',left:'center',top:'middle',style:{text:layout.annotations?.[0]?.text||'',fill:muted,font:'12px sans-serif',textAlign:'center'}}];return base;}
  const first=traces[0];
  if(first.type==='pie'){
   const values=first.values||[],labels=first.labels||[];base.legend.bottom=8;
   base.tooltip.formatter=p=>`${escape(p.name)}<br><b>${p.value}</b> · ${p.percent}%`;
   base.series=[{type:'pie',name:'Trạng thái',radius:['57%','76%'],center:['50%','44%'],avoidLabelOverlap:true,itemStyle:{borderColor:'#fff',borderWidth:4,borderRadius:7},label:{show:false},emphasis:{scale:true,scaleSize:6},data:labels.map((name,i)=>({name,value:values[i],itemStyle:{color:first.marker?.colors?.[i]||colors[i%colors.length]}}))}];
   const total=values.reduce((a,b)=>a+b,0);base.graphic=[{type:'group',left:'center',top:'35%',children:[{type:'text',style:{text:String(total),fill:'#274c3a',font:'700 25px sans-serif',textAlign:'center'}},{type:'text',top:30,style:{text:'mẫu',fill:muted,font:'11px sans-serif',textAlign:'center'}}]}];return base;
  }
  if(first.type==='heatmap'){
   const xs=first.x||[],ys=first.y||[],matrix=first.z||[];const vals=[];
   matrix.forEach((row,y)=>{if(!row.some(Number))return;row.forEach((v,x)=>vals.push([x,y,v]));});
   base.grid={left:mobile?52:65,right:mobile?25:35,top:28,bottom:mobile?132:125,containLabel:true};
   base.xAxis=axis('category',xs,{rotate:mobile?55:40,title:{text:'Nhãn dự đoán'},nameGap:mobile?70:65});base.yAxis=axis('category',ys,{inverse:true,title:{text:'Nhãn thật'},nameGap:65});
   base.visualMap={min:0,max:layout.xaxis?.title?.text==='Nhãn dự đoán'&&id==='model-confusion'&&document.getElementById('confusion-mode')?.value==='normalized'?100:Math.max(1,...vals.map(v=>v[2])),orient:'horizontal',left:'center',bottom:1,itemWidth:8,itemHeight:80,text:['Cao','Thấp'],textStyle:{color:muted,fontSize:10},inRange:{color:['#eef6f0','#b2d9c0','#24664d']}};
   base.tooltip.formatter=p=>`Thật: ${escape(ys[p.value[1]])}<br>Dự đoán: ${escape(xs[p.value[0]])}<br><b>${Number(p.value[2]).toLocaleString('vi-VN',{maximumFractionDigits:1})}${document.getElementById('confusion-mode')?.value==='normalized'?'%':''}</b>`;
   base.series=[{type:'heatmap',data:vals,itemStyle:{borderColor:'#fff',borderWidth:1},emphasis:{itemStyle:{shadowBlur:8,shadowColor:'#315d4440'}}}];return base;
  }
  const horizontal=first.type==='bar'&&first.orientation==='h';
  const scatter=first.type==='scatter';
  const scatterValues=scatter?(traces.find(t=>t.x?.length)?.x||[]):[];
  const numericScatter=scatter&&(layout.xaxis?.type==='date'?false:layout.xaxis?.type==='linear'?true:scatterValues.every(x=>typeof x==='number'));
  const timeScatter=scatter&&!numericScatter;
  let categories=horizontal?first.y:scatter?null:first.x;
  categories=categories||[];
  let xType=horizontal?'value':scatter?(timeScatter?'time':'value'):'category';
  let yType=horizontal?'category':'value';
  const longLabels=categories.length>8;
  base.grid.bottom=longLabels?(mobile?105:90):70;
  if(title(layout.xaxis))base.grid.bottom+=14;
  base.xAxis=axis(xType,xType==='category'?categories:undefined,{...layout.xaxis,rotate:longLabels?(mobile?50:35):0,nameGap:longLabels?67:34});
  base.yAxis=axis(yType,yType==='category'?categories:undefined,{...layout.yaxis,nameGap:36});
  if(layout.xaxis?.tickformat)base.xAxis.axisLabel.formatter=v=>Math.round(v*100)+'%';
  if(layout.yaxis?.tickformat)base.yAxis.axisLabel.formatter=v=>Math.round(v*100)+'%';
  base.legend.show=traces.length>1;
  if(base.legend.show)base.grid.bottom+=20;
  if(id.endsWith('-series')){
   base.dataZoom=[{type:'inside',xAxisIndex:0,filterMode:'none',zoomOnMouseWheel:'shift',moveOnMouseMove:false}];
   base.toolbox={right:12,top:0,feature:{dataZoom:{yAxisIndex:'none',title:{zoom:'Chọn vùng để zoom',back:'Đặt lại zoom'}}},iconStyle:{borderColor:'#789486'}};
  }
  base.tooltip.formatter=p=>{
   const t=traces[p.seriesIndex],i=p.dataIndex;const info=t.customdata?.[i];const extra=t.text?.[i];
   const x=Array.isArray(p.value)?p.value[0]:horizontal?p.name:p.name;const y=Array.isArray(p.value)?p.value[1]:p.value;
   const number=horizontal?y:y;
   return `${escape(extra||p.name||t.name||'Kết quả')}<br><b>${escape(typeof number==='number'?Number(number.toFixed(3)):number)}</b>${info!=null?'<br>'+escape(info):''}${timeScatter?'<br>'+escape(x):''}`;
  };
  base.series=traces.map((t,i)=>{
   const color=typeof t.marker?.color==='string'?t.marker.color:typeof t.line?.color==='string'?t.line.color:colors[i%colors.length];
   if(t.type==='bar')return {type:'bar',name:t.name||'Dự đoán',data:(horizontal?t.x:t.y)||[],barMaxWidth:38,itemStyle:{color:Array.isArray(t.marker?.color)?p=>t.marker.color[p.dataIndex]:color,borderRadius:horizontal?[0,8,8,0]:[8,8,0,0]},emphasis:{focus:'series'},label:{show:categories.length<=8,position:horizontal?'right':'top',color:text,fontSize:11,formatter:p=>Number(p.value).toLocaleString('vi-VN',{maximumFractionDigits:1})}};
   return {type:'line',name:t.name||'Dự đoán',data:(t.x||[]).map((x,j)=>[x,t.y?.[j]]),smooth:true,showSymbol:true,symbol:'circle',symbolSize:7,lineStyle:{width:2.5,color,type:t.line?.dash?'dashed':'solid'},itemStyle:{color,borderColor:'#fff',borderWidth:2},areaStyle:t.fill==='tozeroy'?{color:'rgba(128,185,158,.14)'}:undefined,connectNulls:false};
  });
  return base;
 }
 // Vẽ hoặc cập nhật biểu đồ theo dữ liệu mới.
 async function render(id,traces,layout={},options={}){
  const el=document.getElementById(id);if(!el)return;
  let instance=instances.get(id);
  if(!instance){instance=echarts.init(el,null,{renderer:'svg',width:el.clientWidth||800,height:el.clientHeight||330});instances.set(id,instance);}
  instance.off('click');if(options.onClick)instance.on('click',p=>options.onClick({points:[{y:p.name,x:p.name}]}));
  instance.setOption(build(traces,layout,id),{notMerge:true});
  el.dataset.chartReady='true';
 }
 // Cập nhật kích thước các biểu đồ đang mở.
 function resize(){for(const [id,chart] of instances){const el=document.getElementById(id);if(el?.offsetParent&&el.clientWidth)chart.resize({width:el.clientWidth,height:el.clientHeight});}}
 // Xuất biểu đồ thành ảnh PNG hoặc SVG.
 async function save(id,format){
  const original=instances.get(id);if(!original)throw Error('Biểu đồ chưa sẵn sàng');
  const container=document.createElement('div');Object.assign(container.style,{position:'fixed',left:'-10000px',top:'0',width:'1600px',height:'1000px'});document.body.append(container);
  const copy=echarts.init(container,null,{renderer:'svg',width:1600,height:1000});
  try{
   const option=original.getOption();option.animation=false;option.backgroundColor='#fff';option.toolbox={show:false};
   const heading=document.getElementById(id)?.closest('.insight-chart')?.querySelector('h3')?.textContent||'WildTrack Vision';
   option.title={text:heading,left:45,top:24,textStyle:{fontFamily:'sans-serif',fontSize:23,fontWeight:700,color:'#234b38'}};
   if(option.grid?.[0])option.grid[0].top=80;
   if(option.series?.[0]?.type==='pie'){option.series[0].center=['50%','47%'];if(option.graphic?.[0])option.graphic[0].top='38%';}
   copy.setOption(option,true);
   const svg=copy.renderToSVGString();let url;
   if(format==='svg')url=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml;charset=utf-8'}));
   else{
    const svgURL=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml;charset=utf-8'}));
    try{const image=new Image();await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=()=>reject(Error('Không thể xuất PNG'));image.src=svgURL;});const canvas=document.createElement('canvas');canvas.width=3200;canvas.height=2000;const ctx=canvas.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0,canvas.width,canvas.height);const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));if(!blob)throw Error('Không thể xuất PNG');url=URL.createObjectURL(blob);}finally{URL.revokeObjectURL(svgURL);}
   }
   const a=document.createElement('a');a.href=url;a.download=`wildtrack-${id}.${format}`;a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
  }finally{copy.dispose();container.remove();}
 }
 return {render,resize,save,instances};
})();
