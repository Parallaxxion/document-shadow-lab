const $=id=>document.getElementById(id)
let labMode=false,source,data,sequence=0,magnify=false
function position(n){$('split').value=n;$('frame').style.setProperty('--pos',n+'%');$('ratio').textContent=n+'%'}
$('split').oninput=e=>position(e.target.value)
function fit(){
 if(!data)return
 const s=$('stage'),k=Math.min((s.clientWidth-24)/data.width,(s.clientHeight-24)/data.height)
 Object.assign($('frame').style,{width:data.width*k+'px',height:data.height*k+'px'})
}
new ResizeObserver(fit).observe($('stage'))
$('zoom').onclick=()=>{magnify=!magnify;$('zoom').classList.toggle('active',magnify);$('lens').style.display='none';$('hint').textContent=magnify?'在图片上移动查看 3 倍细节':'左右拖动分隔线，对比同一位置的文字和纸面'}
$('split').onpointermove=e=>{
 if(!magnify||!data)return
 const b=e.target.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top,l=$('lens'),ctx=l.getContext('2d')
 Object.assign(l.style,{display:'block',left:Math.max(0,Math.min(b.width-180,x-90))+'px',top:Math.max(0,Math.min(b.height-180,y-90))+'px'})
 ctx.fillStyle='#eee';ctx.fillRect(0,0,360,360)
 const a=x/b.width*data.width,c=y/b.height*data.height,r=30*data.width/b.width
 ctx.drawImage($(x/b.width*100<+$('split').value?'before':'after'),a-r,c-r,2*r,2*r,0,0,360,360)
}
$('split').onpointerleave=()=>$('lens').style.display='none'
function show(){
 $('before').src=data.original;$('after').src=data.output
 $('pdf').disabled=false;$('download').href=data.output;$('size').textContent=data.width+' × '+data.height
 position(50);fit()
}
function invalidate(){
 if(labMode)work();
 sequence++;$('pdf').disabled=true;$('download').removeAttribute('href');$('status').textContent='设置已变更，点击处理照片更新结果';$('apply').disabled=false
 $('after').src=$('before').src;$('right').textContent='待处理';$('lens').style.display='none'
}
async function render(){
 if(!source)return
 const id=++sequence
 $('apply').disabled=true;$('status').textContent='正在校正光照…'
 try{
 const res=await fetch('process?mode='+$('mode').value+'&lab='+labMode+'&side='+$('side').value+'&power='+$('power').value/100,{method:'POST',body:source})
 const val=await res.json();if(id!==sequence)return
 if(!res.ok)throw Error(val.detail)
 data=val;$('frame').style.visibility='visible';show();$('right').textContent='处理后';if(labMode)compareStages();$('status').textContent='处理完成，可保存 PNG'
 }catch(err){if(id===sequence)$('status').textContent=err.message}
 finally{if(id===sequence)$('apply').disabled=false}
}
async function choose(file,name,index){
 if(!file)return
 invalidate();const id=sequence;source=null;data=null;$('size').textContent=''
 $('frame').style.visibility='hidden';$('status').textContent='读取照片…'
 try{
 if(index!=null){const response=await fetch('sample/'+index);if(!response.ok)throw Error('样例加载失败');file=await response.blob()}
 if(id!==sequence)return
 if(file.size>16777216)throw Error('图片过大，请选择 16 MB 以内的文件')
 const img=new Image(),url=URL.createObjectURL(file)
 img.src=url;try{await img.decode()}finally{URL.revokeObjectURL(url)}
 if(id!==sequence)return
 source=file;$('filename').textContent=name
 Array.from($('examples').children).forEach((b,i)=>b.classList.toggle('active',i===index))
 await render()
 }catch(e){if(id===sequence)$('status').textContent=e.message}
}
$('upload').onchange=e=>{const f=e.target.files[0];choose(f,f?.name);e.target.value=''}
$('drop').onkeydown=e=>{if(e.key==='Enter')$('upload').click()}
document.onpaste=e=>{const f=e.clipboardData.files[0];if(f)choose(f,f.name)}
document.ondragover=e=>e.preventDefault()
document.ondrop=e=>{e.preventDefault();const f=e.dataTransfer.files[0];choose(f,f?.name)}
$('power').oninput=()=>{$('value').textContent=$('power').value+'%';invalidate()}
$('side').onchange=invalidate;$('apply').onclick=render
$('reset').onclick=()=>{if(magnify)$('zoom').click();$('power').value=$('mode').value==='reading'?85:100;$('value').textContent=$('power').value+'%';$('side').value=1600;invalidate();render()}
;['样例一','样例二','样例三','样例四'].forEach((n,i)=>{let b=document.createElement('button');b.innerHTML='<img alt="" src="sample/'+i+'">'+n;b.onclick=()=>choose(true,n,i);$('examples').append(b)})
$('examples').firstChild.click()
const stages={v5:'V5 净纸',natural:'V6 自然',hd:'V6 高清',paper:'V6 纸面',mask:'V6 笔迹权重',original:'原图',v2:'V2 文字保护',v3:'V3 自适应',reading:'V4 边界校正',output:'工作台结果',background:'估计背景',confidence:'基础阴影权重',edge:'边缘修正权重',stroke:'暗笔画分数'}
for(const el of [$('first'),$('second')]){
 for(const [k,n] of Object.entries(stages))el.add(new Option(n,k))
 el.onchange=compareStages
}
$('first').value='v5';$('second').value='hd'
for(const [title,l,r] of [['V5 与高清','v5','hd'],['自然与高清','natural','hd'],['笔迹权重','original','mask'],['V2 与 V3','v2','v3'],['V3 与 V4','v3','reading'],['背景估计','original','background'],['笔画保护区域','original','stroke'],['阴影权重变化','confidence','edge'],['最终效果','original','output']]){
 const b=document.createElement('button');b.textContent=title;b.onclick=()=>{$('first').value=l;$('second').value=r;compareStages()};$('presets').append(b)
}
function histogram(img){
 const canvas=document.createElement('canvas');canvas.width=img.naturalWidth;canvas.height=img.naturalHeight
 const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0)
 const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data,h=new Uint32Array(256)
 for(let i=0;i<pixels.length;i+=4)h[Math.round(.299*pixels[i]+.587*pixels[i+1]+.114*pixels[i+2])]++
 return h
}
let generation=0
async function compareStages(){
 if(!labMode||!data?.edge)return
 const token=++generation,l=$('first').value,r=$('second').value
 $('before').src=data[l];$('after').src=data[r];$('left').textContent=stages[l];$('right').textContent=stages[r]
 $('legend').textContent='蓝 · '+stages[l]+'　橙 · '+stages[r]
 $('explain').textContent=({hd:'实验室的 V5、自然与高清均按 100% 强度比较。高清模式会改变纸张底色。',mask:'越白表示保留越多局部对比度。浅色线条和透印仍可能混淆。',edge:'越白代表局部校正权重越大。边缘修正会参考附近纸面的亮度变化。',stroke:'越白表示局部越暗，算法减少对这些像素的额外提亮。深色图案也可能被选中。',background:'通过闭运算和加权高斯滤波估计纸面光照，尽量排除文字。',v3:'V3 对接近目标亮度的纸面减少校正。V2 为完整增益，V3 使用工作台强度。',reading:'V4 结合局部边缘修正权重。可观察阴影交界处和正常区域的变化。'})[r]||'横轴表示灰度，纵轴表示各灰度的像素数。'
 try{await Promise.all([$('before').decode(),$('after').decode()])}catch{return}
 if(token!==generation||!labMode)return
 const hs=[histogram($('before')),histogram($('after'))],peak=Math.max(...hs[0],...hs[1]),ctx=$('hist').getContext('2d')
 ctx.clearRect(0,0,560,200)
 hs.forEach((h,i)=>{ctx.strokeStyle=['#0068ad','#d36c22'][i];ctx.lineWidth=3;ctx.beginPath();h.forEach((n,j)=>ctx.lineTo(j*559/255,197-n*190/peak));ctx.stroke()})
}
function tab(on){
 labMode=on;$('controls').hidden=on;$('analysis').hidden=!on
 $('home').classList.toggle('on',!on);$('lab').classList.toggle('on',on)
}
function work(){tab(false);$('left').textContent='原图';$('right').textContent='处理后';if(data)show()}
$('back').onclick=$('home').onclick=()=>{if(labMode)work()}
$('lab').onclick=async()=>{
 if(!source||!$('download').hasAttribute('href')){$('hint').textContent='请先在工作台完成处理';return}
 tab(true)
 if(data.edge)compareStages()
 else{$('hint').textContent='正在计算中间图…';await render();if(!data?.edge)work();$('hint').textContent='左右拖动分隔线查看差异'}
}
$('mode').onchange=()=>{
 const ocr=$('mode').value==='ocr'
 $('note').textContent=$('mode').value==='hd'?'V6 · 白纸文字优先，浅色图表建议用自然保真':$('mode').value==='natural'?'V6 · 保留纸色并加强浅色细线':$('mode').value==='scan'?'V5 · 适合白纸文字，浅笔迹可降低强度':ocr?'V2 · 输出供识别的图片，不提取文字':'V4 · 优先改善纸面亮度和阴影边界'
 $('power').value=$('mode').value==='reading'?85:100;$('value').textContent=$('power').value+'%'
 invalidate();render()
}
$('pdf').onclick=async()=>{
 const id=sequence;$('pdf').disabled=true
 try{
 const response=await fetch('process?pdf=true&mode='+$('mode').value+'&side='+$('side').value+'&power='+$('power').value/100,{method:'POST',body:source})
 if(!response.ok)throw Error()
 const pdf=await response.blob();if(id!==sequence)return
 const a=document.createElement('a');a.href=URL.createObjectURL(pdf);a.download='文档增强.pdf';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000)
 }catch{$('status').textContent='PDF 导出失败，请重新处理'}
 finally{if(id===sequence)$('pdf').disabled=false}
}
