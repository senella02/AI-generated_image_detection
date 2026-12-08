import fs from "node:fs/promises";
import path from "node:path";
import {execFileSync} from "node:child_process";
import {Presentation,PresentationFile} from "file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1205-1369-0_26.1205.1369.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";
import {makeSpeakerNotesParagraphs,applyPresentationChartFont,finalizePresentation} from "file:///C:/Users/User/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations/container_tools/artifact_tool_utils.mjs";
import {defineLayoutSlot,fillLayoutSlot,addSlideNumber} from "file:///C:/Users/User/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations/container_tools/native_layout_slots.mjs";

const root=path.resolve("clip_zeroshot/presentation/simple_v2");
const out=path.join(root,"output");
const build=path.join(root,".build");
const runtime="C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1205-1369-0_26.1205.1369.0_x64__3k8sg7r9htsxt/dependencies";
const skill="C:/Users/User/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations";
const FONT="Tahoma";
const C={ink:"#143247",teal:"#147D76",orange:"#C37143",purple:"#77609B",muted:"#526879",bg:"#FAFCFD",pale:"#EDF3F5",line:"#D8E2E8"};
const rows=JSON.parse(await fs.readFile(path.join(build,"metrics.json"),"utf8"));
const value=(condition,set,key)=>Number(rows.find(r=>r.experiment==="clip_"+condition&&r.testset===set)[key]);
const paper="https://proceedings.mlr.press/v139/radford21a.html";
const ojha="https://arxiv.org/abs/2302.10174";
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const master=deck.masters.add("Simple Member D");
const layout=deck.layouts.add("One point per slide");
layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:"Title",type:"title",index:0,
  position:{left:64,top:65,width:1152,height:85},
  style:{typeface:FONT,fontSize:"31pt",bold:true,color:C.ink,insets:0}});
const subtitleSlot=defineLayoutSlot(layout,{name:"Subtitle",type:"subtitle",index:1,
  position:{left:64,top:155,width:1152,height:65},
  style:{typeface:FONT,fontSize:"20pt",color:C.muted,insets:0}});
addSlideNumber(master,{position:{left:1175,top:675,width:45,height:24},
  style:{typeface:FONT,fontSize:"10.5pt",color:C.muted,insets:0,alignment:"right"}});
const pages=[];
function text(s,name,content,x,y,w,h,size=23,bold=false,color=C.ink,alignment="left"){
 const sh=s.shapes.add({name,geometry:"textbox",position:{left:x,top:y,width:w,height:h},
   fill:"none",line:{style:"solid",fill:"none",width:0}});
 sh.text=content;
 sh.text.style={typeface:FONT,fontSize:size+"pt",bold,color,alignment,insets:0,verticalAlignment:"top"};
 return sh;
}
function box(s,content,x,y,w,h){
 const sh=s.shapes.add({name:"Diagram "+content,geometry:"rect",position:{left:x,top:y,width:w,height:h},
   fill:C.pale,line:{style:"solid",fill:C.line,width:1}});
 sh.text=content;
 sh.text.style={typeface:FONT,fontSize:"22pt",color:C.ink,alignment:"center",verticalAlignment:"middle",insets:15};
 return sh;
}
function arrow(s,a,b,fromSide="right",toSide="left"){
 s.shapes.connect(a,b,{kind:"elbow",fromSide,toSide,line:{style:"solid",fill:C.muted,width:2},
   tail:{type:"triangle",width:"sm",length:"sm"}});
}
async function image(s,name,x,y,w,h,fit="contain"){
 const data=await fs.readFile(path.join(out,"assets",name+".png"));
 s.images.add({blob:data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength),
   contentType:"image/png",alt:name,fit,position:{left:x,top:y,width:w,height:h}});
}
function notes(s,script,sources){
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[script],sources});
}
function page(title,subtitle,section,script,sources,team){
 const s=deck.slides.add({layoutId:layout.id});s.background.fill=C.bg;
 fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subtitleSlot,subtitle);
 text(s,"Section",section,64,28,1100,28,12,false,C.teal);
 text(s,"Source",section==="แนวคิดจากงานวิจัย"?"ที่มา Radford และคณะ (2021) และ Ojha และคณะ (2023)":
   section==="โมเดลของ D"?"ใช้ CLIP ViT-B/32 น้ำหนัก OpenAI อ้างอิง Radford และคณะ (2021)":
   "ที่มา CIFAKE และผลทดลองของ Member D",64,675,1080,24,10.5,false,C.muted);
 notes(s,script,sources);pages.push({title,subtitle,script,sources,team});return s;
}
function chart(s,type,categories,series,pos,options={}){
 const result=s.charts.add(type,{position:pos,categories,
   series:series.map(r=>({...r,values:r.values.map(v=>Number(v.toPrecision(12)))})),
   hasLegend:false,chartFill:C.bg,plotAreaFill:C.bg,
   chartLine:{style:"solid",fill:"none",width:0},plotAreaLine:{style:"solid",fill:"none",width:0},
   xAxis:{textStyle:{typeface:FONT,fontSize:"16pt"},line:{style:"solid",fill:C.line,width:1}},
   yAxis:{min:0,max:1,majorUnit:0.2,numberFormatCode:"0%",textStyle:{typeface:FONT,fontSize:"15pt"},
     majorGridlines:{style:"solid",fill:C.line,width:1}},
   ...options});
 applyPresentationChartFont(result,{fontFamily:FONT});return result;
}

let s=deck.slides.add();s.background.fill=C.ink;
await image(s,"original",640,0,640,720,"cover");
text(s,"Section","CIFAKE   Member D",64,70,530,45,18,false,"#94DBD0");
text(s,"Title","ภาพจริง\nหรือภาพ AI?",64,220,530,220,44,true,"#FFFFFF");
text(s,"Subtitle","วิธีเตรียมภาพ\nและผลทดสอบของ CLIP",64,510,530,120,24,false,"#DAE8ED");
const caption=box(s,"ภาพจริงจาก CIFAKE\nต้นฉบับขนาด 32×32",780,585,435,85);
caption.fill="#FFFFFF";caption.text.style={typeface:FONT,fontSize:"18pt",color:C.ink,insets:12};
const opening="งานส่วนของ D มีสองส่วน คือเตรียมภาพให้ทุกคนในทีมใช้ร่วมกัน และทดลอง CLIP เพื่อแยกภาพจริงกับภาพที่ AI สร้าง เราจะดูว่ารูปแบบภาพที่ต่างกันทำให้ผลเปลี่ยนอย่างไร และเมื่อเปลี่ยนแหล่งภาพ โมเดลยังทำงานได้แค่ไหน ภาพที่ใช้มีขนาดต้นฉบับเพียง 32 คูณ 32 พิกเซล";
notes(s,opening,["AI_Image_Detection_Project_Plan_2.md","CIFAKE clean test idx 891, REAL"]);
pages.push({title:"ภาพจริงหรือภาพ AI?",subtitle:"วิธีเตรียมภาพและผลทดสอบของ CLIP",script:opening,
  sources:["AI_Image_Detection_Project_Plan_2.md"],team:"ปกตัวอย่าง ยุบรวมกับปกทีมได้"});

s=page("CLIP ใช้ข้อความช่วยจำแนกภาพ","เราต้องการรู้ว่าวิธีนี้แยกภาพจริงกับภาพ AI ได้เพียงใด","แนวคิดจากงานวิจัย",
 "CLIP เรียนรู้ความสัมพันธ์ระหว่างภาพกับข้อความ จึงใช้คำอธิบายช่วยระบุคลาสของภาพได้ งานของ Ojha นำเวกเตอร์ภาพจาก CLIP ไปใช้ตรวจภาพสร้างร่วมกับตัวจำแนก สำหรับงานของเรา จะให้ CLIP เปรียบเทียบภาพกับคำอธิบายสองฝั่ง คือภาพจริงกับภาพสังเคราะห์ แล้วดูว่าทำงานได้ดีเพียงใดกับข้อมูลขนาดเล็ก",
 [paper,ojha],"Literature ของ D ในสไลด์ทีม 4");
text(s,"Panel heading","CLIP",64,260,530,55,30,true,C.teal);
text(s,"Research idea","เรียนรู้ภาพกับข้อความ\nจึงใช้คำอธิบายกำหนดคลาสได้",64,350,530,145,26);
text(s,"Panel heading","งานของ Ojha",690,260,530,55,30,true,C.teal);
text(s,"Related work","ใช้ข้อมูลที่ CLIP สกัดจากภาพ\nร่วมกับตัวจำแนกภาพจริง/ภาพสร้าง",690,350,530,145,25);
text(s,"Research question","งานเราให้ CLIP เทียบกับคำอธิบาย “ภาพจริง” และ “ภาพสังเคราะห์”",64,575,1152,70,23,true);

s=page("เราเตรียมภาพด้วย 4 วิธี","ใช้สร้างรูปแบบอินพุตและทดสอบภาพที่คุณภาพลดลง","Preprocessing ส่วนกลาง",
 "เราจัดเตรียมภาพสี่วิธี FFT เปลี่ยนภาพเป็นข้อมูลความถี่ เพื่อดูรูปแบบการเปลี่ยนค่าสีในภาพ ส่วน residual เน้นพิกเซลที่ต่างจากรอบข้าง จึงเห็นขอบและรายละเอียดเล็ก ๆ สองวิธีนี้เป็นอีกมุมให้โมเดลดูภาพ ส่วน JPEG กับ blur ใช้สร้างภาพคุณภาพลดลง และใช้เพิ่มความหลากหลายตอนฝึกของเพื่อน สำหรับ CLIP เราทดลองภาพเดิม residual และ FFT บนชุดทดสอบเหล่านี้",
 ["preprocess/__init__.py","preprocess/README.md"],"Preprocessing ของทีม สไลด์ 5");
for(const [i,[name,label,description]] of [
 ["fft","FFT","ดูรูปแบบตามความถี่"],
 ["residual","Residual","เน้นขอบและรายละเอียดเล็ก"],
 ["jpeg_50","JPEG","บีบอัดภาพ"],
 ["blur_1.5","Blur","ทำให้ภาพเบลอ"]
].entries()){
 const x=64+(i%2)*610,y=245+Math.floor(i/2)*190;
 await image(s,name,x,y,150,150);
 text(s,"Panel heading",label,x+185,y+8,375,50,27,true,C.teal);
 text(s,"Method description",description,x+185,y+75,375,90,22);
}
text(s,"CLIP conditions","ภาพที่โมเดลรับมี 3 รูปแบบ   ภาพเดิม, Residual และ FFT\nJPEG / Blur ใช้สร้างชุดทดสอบที่คุณภาพลดลง",64,605,1150,65,19,false,C.muted);

s=page("CLIP เทียบภาพกับคำอธิบายสองแบบ","ใช้โมเดลที่ฝึกมาแล้ว และคงน้ำหนักเดิมตลอดการทดลอง","โมเดลของ D",
 "เราใช้ CLIP รุ่น ViT-B/32 น้ำหนัก OpenAI โดยคงน้ำหนักเดิม โมเดลแปลงภาพกับข้อความเป็นตัวเลขแล้ววัดความใกล้กัน ข้อความ REAL คือ a natural photograph of an object ส่วน FAKE คือ a synthetic image of an object ความหมายคือภาพถ่ายธรรมชาติกับภาพสังเคราะห์ คะแนนฝั่งภาพสังเคราะห์เป็นคะแนน FAKE และเราจะเปลี่ยนรูปแบบภาพตามเงื่อนไขที่ทดสอบ",
 [paper,"clip_zeroshot/run.py scores"],"ส่วน CLIP ในสไลด์ทีม 6–7");
await image(s,"original",64,270,225,225);
text(s,"Image input","ภาพหนึ่งภาพ",64,525,240,45,23);
const input=box(s,"ภาพที่เลือกใช้\nภาพเดิม / Residual / FFT",340,310,300,130);
const model=box(s,"CLIP\nเทียบความคล้าย",720,310,235,130);
const real=box(s,"คำอธิบายฝั่ง REAL\nภาพถ่ายธรรมชาติ",1010,245,220,100);
const fake=box(s,"คำอธิบายฝั่ง FAKE\nภาพสังเคราะห์",1010,450,220,100);
real.text.style={typeface:FONT,fontSize:"17pt",color:C.ink,alignment:"center",verticalAlignment:"middle",insets:10};
fake.text.style={typeface:FONT,fontSize:"17pt",color:C.ink,alignment:"center",verticalAlignment:"middle",insets:10};
arrow(s,input,model);arrow(s,real,model,"left","right");arrow(s,fake,model,"left","right");
text(s,"Model output","ได้คะแนนว่าโมเดลเอนเอียงไปทาง FAKE มากเพียงใด",340,590,875,65,23,true,C.teal);

s=page("เลือกข้อความก่อน แล้วจึงวัดผลจริง","ใช้ validation เลือกข้อความ และใช้ test ประเมินผล","วิธีทดลอง",
 "เราลองข้อความสามคู่บน validation หนึ่งหมื่นภาพ แล้วเลือกคู่ที่ให้ accuracy สูงสุด ได้ 54.47 เปอร์เซ็นต์ จากนั้นใช้คู่เดิมกับจุดตัดสิน 0.5 คือคะแนน FAKE ตั้งแต่ 0.5 ขึ้นไปจะทายเป็น FAKE ชุดทดสอบมีภาพเดิมหนึ่งชุด JPEG สามระดับ blur สามระดับ และ OtherGen สองชุด รวมเก้าชุด เมื่อลองสามรูปแบบภาพจึงได้ 27 ผลทดลอง",
 ["clip_zeroshot/prompts.json","clip_zeroshot/run.py select/evaluate"],"Protocol ของ CLIP ในสไลด์ทดลองของทีม");
const a=box(s,"เลือกข้อความ\nลอง 3 คู่\nValidation 10,000 ภาพ",64,280,340,170);
const b=box(s,"ล็อกการตั้งค่า\nใช้ข้อความคู่เดิม\nThreshold 0.5",470,280,340,170);
const c=box(s,"ทดสอบจริง\n3 รูปแบบภาพ\n9 ชุดทดสอบ",876,280,340,170);
arrow(s,a,b);arrow(s,b,c);
text(s,"Experiment total","รวม 27 ผลทดลอง",64,520,1152,65,31,true,C.teal,"center");
text(s,"Dataset types","ภาพเดิม, JPEG, Blur และภาพจาก generator อื่น",64,610,1152,45,22,false,C.muted,"center");

s=page("ผลบน clean test ยังแยกสองคลาสได้จำกัด","ทดสอบ 20,000 ภาพ โดย REAL และ FAKE มีจำนวนเท่ากัน","ผลที่ได้",
 "กราฟแสดงสัดส่วนภาพที่ทายถูกทั้งหมด ภาพเดิมได้ 54.36 เปอร์เซ็นต์ ส่วน residual กับ FFT อยู่ประมาณ 50 เปอร์เซ็นต์ เมื่อดูภาพ FAKE โดยเฉพาะ ภาพเดิมตรวจพบ 1,442 จากหนึ่งหมื่นภาพ หรือประมาณ 14 จาก 100 ภาพ ส่วน residual และ FFT ทายเกือบทุกภาพเป็น FAKE จึงได้คะแนนรวมใกล้ 50 เปอร์เซ็นต์ ผลนี้บอกว่า CLIP ในการตั้งค่านี้ยังแยกภาพได้จำกัด",
 ["clip_zeroshot/metrics.csv rows clean"],"ผล CLIP สำหรับตารางรวมของ B และ analysis ของ D");
chart(s,"bar",["ภาพเดิม","Residual","FFT"],[{name:"Accuracy",
 values:["raw","res","fft"].map(k=>value(k,"clean","accuracy")),fill:C.teal,valuesFormatCode:"0.0%",
 points:[{idx:0,fill:C.teal},{idx:1,fill:C.orange},{idx:2,fill:C.purple}]}],
 {left:64,top:245,width:650,height:340},{
 barOptions:{direction:"column",grouping:"clustered",gapWidth:100},
 dataLabels:{showValue:true,position:"outEnd",numberFormatCode:"0.0%",numberFormatSourceLinked:false,
   textStyle:{typeface:FONT,fontSize:"20pt"}}});
text(s,"Panel heading","ภาพเดิมตรวจพบ FAKE",790,265,420,50,24,true);
text(s,"Recall","14 / 100",790,335,420,90,44,true,C.teal);
text(s,"Recall definition","ภาพโดยประมาณ\nFAKE Recall 14.42%",790,440,420,100,23);
text(s,"Key limitation","Residual และ FFT ทายเกือบทุกภาพเป็น FAKE",64,620,1152,45,22,true,C.orange);

s=page("JPEG และ blur เปลี่ยนความผิดพลาดของโมเดล","Accuracy ของ CLIP raw บนภาพเสื่อมคุณภาพอยู่ประมาณ 53–56%","ผลเมื่อภาพคุณภาพลดลง",
 "เมื่อใช้ภาพที่บีบอัดหรือเบลอ accuracy ของ CLIP raw ยังอยู่ประมาณ 53 ถึง 56 เปอร์เซ็นต์ แต่ต้องดูว่าผิดกับภาพประเภทใดด้วย ตัวอย่าง blur ระดับ 1.5 ทำให้ตรวจพบ FAKE เพิ่มเป็น 46.10 เปอร์เซ็นต์ พร้อมกับทายภาพจริงเป็น FAKE มากขึ้นเป็น 3,709 จากหนึ่งหมื่นภาพ ดังนั้นคะแนนรวมที่ใกล้กันอาจเกิดจากความผิดพลาดที่เปลี่ยนรูปแบบได้",
 ["clip_zeroshot/metrics.csv clip_raw clean/jpeg/blur"],"Robustness ในสไลด์ 8 และ analysis ในสไลด์ 9–10");
chart(s,"line",["Clean","JPEG 90","JPEG 70","JPEG 50","Blur 0.5","Blur 1.0","Blur 1.5"],[
 {name:"CLIP raw",values:["clean","jpeg_q90","jpeg_q70","jpeg_q50","blur_s0.5","blur_s1.0","blur_s1.5"].map(k=>value("raw",k,"accuracy")),
 line:{style:"solid",fill:C.teal,width:3},marker:{symbol:"circle",size:7,fill:C.teal},valuesFormatCode:"0.0%"}],
 {left:64,top:240,width:1152,height:300},{
 dataLabels:{showValue:true,position:"top",numberFormatCode:"0.0%",numberFormatSourceLinked:false,
   textStyle:{typeface:FONT,fontSize:"15pt"}}});
text(s,"Blur example","Blur 1.5 ตรวจพบ FAKE 46.10%\nและทายภาพจริงผิดเป็น FAKE 3,709 / 10,000 ภาพ",64,575,1152,85,22,false,C.muted);

s=page("ผลต่างกันมากเมื่อเปลี่ยนชุดภาพจริง","OtherGen A และ B ใช้ภาพ FAKE ชุดเดียวกัน","ผลบนข้อมูลแหล่งใหม่",
 "OtherGen A กับ B มีภาพ FAKE ชุดเดียวกัน แต่ใช้ชุดภาพจริงต่างกัน CLIP raw ได้ accuracy 75.12 เปอร์เซ็นต์บน A และ 51.42 เปอร์เซ็นต์บน B ทั้งสองชุดตรวจพบ FAKE เท่ากันที่ 55.96 เปอร์เซ็นต์ ความต่างเกิดที่ภาพจริง โดยจำนวนที่ทายผิดเป็น FAKE เพิ่มจาก 143 เป็น 1,328 ภาพ ผลนี้ทำให้เราต้องดูแหล่งภาพจริงร่วมกับความสามารถข้าม generator",
 ["clip_zeroshot/metrics.csv othergen_a/b","FAKE arrays in test_othergen_a.npz and test_othergen_b.npz verified identical"],"Generalization ในสไลด์ 8 และ analysis ของ D");
chart(s,"bar",["OtherGen A","OtherGen B"],[{name:"CLIP raw",values:["othergen_a","othergen_b"].map(k=>value("raw",k,"accuracy")),
 fill:C.teal,valuesFormatCode:"0.00%"}],{left:64,top:255,width:660,height:360},{
 barOptions:{direction:"column",grouping:"clustered",gapWidth:110},
 dataLabels:{showValue:true,position:"outEnd",numberFormatCode:"0.00%",numberFormatSourceLinked:false,
   textStyle:{typeface:FONT,fontSize:"21pt"}}});
text(s,"Panel heading","ภาพจริงที่ถูกทายเป็น FAKE",780,270,440,75,24,true,C.orange);
text(s,"Real errors","A   143 / 2,500\nB   1,328 / 2,500",780,390,440,130,28);
text(s,"Fake recall","ตรวจพบ FAKE เท่ากัน 55.96%",780,575,440,70,21,true,C.teal);

s=page("เราได้เรียนรู้อะไรจาก CLIP รอบนี้","ผลนี้ใช้กับโมเดล ข้อความ และการตั้งค่าที่เราทดลอง","สรุป",
 "ข้อค้นพบหลักมีสามข้อ ภาพเดิมให้ผลดีที่สุดในสามเงื่อนไขบน clean test แต่ยังตรวจพบภาพ FAKE ได้น้อย residual กับ FFT ทำให้โมเดลทายเป็น FAKE เกือบทั้งหมด และผลบนข้อมูลใหม่ไวต่อชุดภาพจริง การทดลองนี้จึงแสดงขอบเขตของ CLIP zero-shot ในการตั้งค่าของเรา ภาพต้นทางขนาดเล็กและการลองข้อความเพียงสามคู่เป็นข้อจำกัดที่ต้องรายงาน ก่อนนำผลไปเทียบกับ SVM, CNN และ ViT ของทีม",
 ["clip_zeroshot/metrics.csv","clip_zeroshot/prompts.json"],"ข้อสรุปในสไลด์ทีม 9–10");
for(const [i,[heading,body,color]] of [
 ["ภาพเดิม","ตรวจพบ FAKE\nเพียง 14.42%",C.teal],
 ["Residual / FFT","ทาย FAKE\nเกือบทุกภาพ",C.orange],
 ["ข้อมูลแหล่งใหม่","ผลไวต่อ\nชุดภาพจริง",C.purple]
].entries()){
 const x=64+i*397;
 text(s,"Panel heading",heading,x,270,355,70,26,true,color);
 text(s,"Summary point",body,x,365,355,150,27);
}
text(s,"Limits","ขอบเขตการทดลอง\nภาพ 32×32, prompt 3 คู่ และ threshold 0.5",64,570,1152,90,22,false,C.muted);

await fs.writeFile(path.join(build,"pages.json"),JSON.stringify(pages,null,2));
const script=["บทพูดประกอบสไลด์ Member D ฉบับกระชับ","",
 "จัดลำดับการพูดจากแนวคิด วิธีเตรียมภาพ วิธีทดลอง แล้วจึงอ่านผล",
 "หน้าละประมาณ 30–45 วินาที ปรับตามจังหวะพูดของผู้บรรยาย",
 "ตัวอย่างเปรียบเทียบ CLIP กับ SVM ยังต้องเติมหลังได้รับ CSV ของ A",""];
for(const [i,p] of pages.entries()) script.push("หน้า "+(i+1)+"  "+p.title,"",
 "บทพูด",p.script,"","ตำแหน่งในสไลด์ทีม",p.team,"","แหล่งข้อมูล",...p.sources,"","");
await fs.writeFile(path.join(out,"Speaker_Script_Thai.txt"),script.join("\n"),"utf8");
for(const [i,current] of deck.slides.items.entries()){
 const png=await deck.export({slide:current,format:"png",scale:1});
 await fs.writeFile(path.join(out,"previews",String(i+1).padStart(2,"0")+".png"),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(build,"candidate.pptx");
await(await PresentationFile.exportPptx(deck)).save(candidate);
execFileSync(runtime+"/python/python.exe",[path.join(build,"prepare_workbooks.py")],{stdio:"inherit"});
await finalizePresentation({
 workspaceDir:root,candidatePath:path.join(build,"candidate-ready.pptx"),finalPath:path.join(out,"Member_D_Simple_Thai.pptx"),
 pythonExecutable:runtime+"/python/python.exe",
 integrityValidatorPath:skill+"/container_tools/inspect_presentation_package_integrity.py",
 layoutValidatorPath:skill+"/container_tools/inspect_presentation_layout_geometry.py",
 layoutArgs:["--expected-slide-size-emu","12192000,6858000"],
 requiredNativeChartOwnerSlides:[6,7,8],requiredNativeTableOwnerSlides:[],
 requestedContentSlideCount:8,fontPolicy:{basis:"design",families:[FONT]},
 verifyArtifactToolImport:true,receiptPath:path.join(build,"validation.json")
});
console.log("Simple deck ready");
