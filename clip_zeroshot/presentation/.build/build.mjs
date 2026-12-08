import fs from "node:fs/promises";
import path from "node:path";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { Presentation, PresentationFile } from "file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1205-1369-0_26.1205.1369.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";
import { makeSpeakerNotesParagraphs, applyPresentationChartFont, finalizePresentation } from "file:///C:/Users/User/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations/container_tools/artifact_tool_utils.mjs";
import { defineLayoutSlot, fillLayoutSlot, addSlideNumber } from "file:///C:/Users/User/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations/container_tools/native_layout_slots.mjs";

const root = path.resolve("clip_zeroshot/presentation");
const out = path.join(root, "output");
const build = path.join(root, ".build");
const assets = JSON.parse(await fs.readFile(path.join(build, "assets.json"), "utf8"));
const metrics = JSON.parse(await fs.readFile(path.join(build, "metrics.json"), "utf8"));
const metric = (condition, testset, key) => Number(metrics.find(r => r.experiment === "clip_" + condition && r.testset === testset)[key]);
const FONT = "Tahoma";
const C = { ink:"#143247", teal:"#147D76", orange:"#C37143", purple:"#77609B", muted:"#526879", pale:"#EDF3F5", bg:"#FAFCFD", line:"#D8E2E8", red:"#BA3030" };
const colors = { raw:C.teal, res:C.orange, fft:C.purple };
const sourcePaper = "https://proceedings.mlr.press/v139/radford21a.html";
const sourceOjha = "https://arxiv.org/abs/2302.10174";
const presentation = Presentation.create({slideSize:{width:1280,height:720}});
const master = presentation.masters.add("Member D body");
const layout = presentation.layouts.add("Member D content");
layout.setParentLayoutId(master.id);
const titleSlot = defineLayoutSlot(layout,{name:"Title",type:"title",index:0,
  position:{left:64,top:70,width:1152,height:82},
  style:{typeface:FONT,fontSize:"30pt",bold:true,color:C.ink,insets:0}});
const subtitleSlot = defineLayoutSlot(layout,{name:"Subtitle",type:"subtitle",index:1,
  position:{left:64,top:154,width:1152,height:65},
  style:{typeface:FONT,fontSize:"18pt",color:C.muted,insets:0}});
addSlideNumber(master,{position:{left:1180,top:674,width:40,height:24},
  style:{typeface:FONT,fontSize:"10.5pt",color:C.muted,alignment:"right",insets:0}});
const outline=[];

function text(slide,name,value,x,y,w,h,size=19,bold=false,color=C.ink,alignment="left") {
  const shape=slide.shapes.add({name,geometry:"textbox",position:{left:x,top:y,width:w,height:h},
    fill:"none",line:{style:"solid",fill:"none",width:0}});
  shape.text=value;
  shape.text.style={typeface:FONT,fontSize:size+"pt",bold,color,alignment,verticalAlignment:"top",insets:0};
  return shape;
}
function box(slide,value,x,y,w,h,color=C.pale) {
  const shape=slide.shapes.add({name:"Pipeline "+value,geometry:"rect",position:{left:x,top:y,width:w,height:h},
    fill:color,line:{style:"solid",fill:C.line,width:1}});
  shape.text=value;
  shape.text.style={typeface:FONT,fontSize:"18pt",color:C.ink,alignment:"center",verticalAlignment:"middle",insets:12};
  return shape;
}
function arrow(slide,from,to,fromSide="right",toSide="left") {
  slide.shapes.connect(from,to,{kind:"elbow",fromSide,toSide,
    line:{style:"solid",fill:C.muted,width:2},tail:{type:"triangle",width:"sm",length:"sm"}});
}
async function picture(slide,name,x,y,w,h,fit="contain") {
  const bytes=await fs.readFile(path.join(out,"assets",name+".png"));
  slide.images.add({name,blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:"image/png",alt:name,fit,position:{left:x,top:y,width:w,height:h}});
}
function page(title,subtitle,section,notes,sources,canva) {
  const slide=presentation.slides.add({layoutId:layout.id});
  slide.background.fill=C.bg;
  fillLayoutSlot(slide,titleSlot,title);
  fillLayoutSlot(slide,subtitleSlot,subtitle);
  text(slide,"Section",section,64,30,1120,27,12,false,C.teal);
  const footer = section==="Literature" ? "ที่มา  Radford และคณะ (2021) และ Ojha และคณะ (2023)" :
    section==="Model / CLIP" ? "ที่มา  Radford และคณะ (2021) และการติดตั้ง CLIP ของทีม" :
    "ที่มา  CIFAKE โค้ด preprocessing และผลทดลองของ Member D";
  text(slide,"Source",footer,64,676,1090,24,10.5,false,C.muted);
  slide.speakerNotes.text=makeSpeakerNotesParagraphs({
    cues:[...notes,"แนวทางจัดใน Canva "+canva],sources});
  outline.push({title,subtitle,section,notes,sources,canva});
  return slide;
}
function table(slide,values,x,y,w,h,widths,font=18) {
  const t=slide.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,
    columnWidths:widths,values});
  t.borders.assign({style:"solid",fill:C.line,width:1});
  for(let r=0;r<values.length;r++) {
    t.rows[r].height=h/values.length;
    for(let c=0;c<values[r].length;c++) {
      const cell=t.getCell(r,c);
      cell.fill=r===0?C.ink:(r%2===0?"#F0F5F7":"#FFFFFF");
      cell.text.style={typeface:FONT,fontSize:font+"pt",color:r===0?"#FFFFFF":C.ink,
        bold:r===0,alignment:c===0?"left":"right",verticalAlignment:"middle",insets:10};
    }
  }
  return t;
}
function chart(slide,type,categories,series,pos,options={}) {
  // Excel stores up to 15 significant digits in the editable chart workbook.
  const chartSeries=series.map(item=>({...item,
    values:item.values.map(value=>Number(value.toPrecision(12))),
    ...(item.xValues?{xValues:item.xValues.map(value=>Number(value.toPrecision(12)))}:{})}));
  const result=slide.charts.add(type,{
    position:pos,categories,series:chartSeries,chartFill:C.bg,plotAreaFill:C.bg,
    chartLine:{style:"solid",fill:"none",width:0},
    plotAreaLine:{style:"solid",fill:"none",width:0},
    hasLegend:series.length>1,
    legend:{position:"bottom",overlay:false,textStyle:{typeface:FONT,fontSize:"14pt"}},
    xAxis:{textStyle:{typeface:FONT,fontSize:"14pt"},line:{style:"solid",fill:C.line,width:1}},
    yAxis:{min:0,max:1,majorUnit:0.2,numberFormatCode:"0.0",textStyle:{typeface:FONT,fontSize:"13pt"},
      majorGridlines:{style:"solid",fill:C.line,width:1}},
    ...options});
  applyPresentationChartFont(result,{fontFamily:FONT});
  return result;
}

// Cover uses one actual dataset image, enlarged to show the source resolution.
let slide=presentation.slides.add();
slide.background.fill=C.ink;
await picture(slide,"original",640,0,640,720,"cover");
text(slide,"Section","CIFAKE   Member D",64,70,520,40,17,false,"#94DBD0");
text(slide,"Title","CLIP ตรวจจับ\nภาพ AI\nได้แค่ไหน?",64,185,535,280,42,true,"#FFFFFF");
text(slide,"Subtitle","Preprocessing และผลทดลอง\nด้วย CLIP zero-shot",64,520,530,110,22,false,"#DAE8ED");
const coverNote=box(slide,"ภาพจริงจาก CIFAKE\nต้นฉบับ 32×32 พิกเซล",780,580,435,90,"#FFFFFF");
coverNote.text.style={typeface:FONT,fontSize:"17pt",color:C.ink,alignment:"left",insets:15};
slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[
  "เริ่มด้วยคำถามว่าภาพเล็กเพียง 32×32 ยังมีข้อมูลให้ CLIP แยกที่มาได้มากเพียงใด",
  "ส่วนของ D มีทั้ง preprocessing ที่ทีมใช้ร่วมกันและ CLIP ที่ตรึงน้ำหนักตลอด",
  "ภาพประกอบคือ clean test idx 891 มี label REAL การขยายใช้ nearest neighbour เพื่อให้เห็นพิกเซล",
  "แนวทางจัดใน Canva แบ่งซ้ายครึ่งหนึ่งเป็นพื้นเข้มและข้อความ ขวาเป็นภาพขยายเต็มความสูง"],
  sources:["data/cifake_split.npz X_test[891], y_test[891]","AI_Image_Detection_Project_Plan_2.md"]});
outline.push({title:"CLIP ตรวจจับภาพ AI ได้แค่ไหน?",subtitle:"Preprocessing และผลทดลองด้วย CLIP zero-shot",section:"ปก",notes:["ภาพปกคือ REAL idx 891 ขยายจาก 32×32"],sources:["CIFAKE clean test"],canva:"พื้นซ้าย #143247 ภาพเต็มครึ่งขวา หัวข้อ 42 pt"});

slide=page("จาก CLIP สู่คำถามเรื่องภาพ AI","งานที่เกี่ยวข้องและคำถามที่เราทดลอง","Literature",[
  "Radford และคณะเสนอการเรียนรู้จากภาพกับข้อความ ทำให้ระบุคลาสด้วยภาษาธรรมชาติได้",
  "Ojha และคณะใช้เวกเตอร์ภาพของโมเดลภาพ–ภาษา ร่วมกับ nearest neighbour และ linear probe",
  "งานของเราวัดการเปรียบเทียบภาพกับข้อความสองฝั่งโดยตรง และเปลี่ยนรูปแบบอินพุตเป็น raw, residual และ FFT"
],[sourcePaper,sourceOjha],"สองคอลัมน์ความกว้างเท่ากัน วางคำถามวิจัยเต็มแถวล่าง");
text(slide,"Panel heading","Radford และคณะ (2021)",64,240,530,50,23,true);
text(slide,"Literature text","เรียนรู้ให้ภาพกับคำบรรยาย\nอยู่ในพื้นที่เวกเตอร์ที่เปรียบเทียบกันได้\nแล้วใช้ข้อความกำหนดคลาส",64,320,530,180,20);
text(slide,"Panel heading","Ojha และคณะ (2023)",690,240,530,50,23,true);
text(slide,"Literature text","ใช้เวกเตอร์ภาพจากโมเดล pretrained\nทดลอง nearest neighbour และ linear probe\nเพื่อทดสอบภาพจากหลาย generator",690,320,530,180,20);
text(slide,"Research question","ข้อความ REAL / FAKE แยกภาพขนาด 32×32 ได้เพียงใด?",64,555,1150,80,25,true,C.teal);

slide=page("Preprocessing เป็นขั้นตอนร่วมของทีม","D เตรียมฟังก์ชัน ภาพแปลง และชุดทดสอบให้แต่ละโมเดลใช้","Preprocessing",[
  "FFT กับ residual ใช้สร้าง feature สำหรับ SVM และภาพ RGB สำหรับโมเดลอื่น",
  "JPEG กับ blur ใช้สร้าง test แบบตายตัว และเป็น augmentation ของ A/B/C ตอนฝึก",
  "CLIP มี raw/res/fft ส่วน SVM มี fft/res และรุ่น augmentation ของแต่ละแบบ"
],["preprocess/__init__.py","preprocess/README.md","AI_Image_Detection_Project_Plan_2.md §3"],"ซ้ายเป็นแผนภาพสองเส้นทาง ขวาเป็นตารางว่าแต่ละโมเดลใช้เงื่อนไขใด");
let input=box(slide,"ภาพ RGB\n32×32",64,355,170,95);
let branch=box(slide,"FFT / residual",300,265,220,85);
let feature=box(slide,"Feature / ภาพ\nสำหรับโมเดล",575,265,185,85);
let degrade=box(slide,"JPEG / blur",300,470,220,85);
let test=box(slide,"ชุดทดสอบ /\nข้อมูลฝึก aug",575,470,185,85);
arrow(slide,input,branch);arrow(slide,branch,feature);arrow(slide,input,degrade);arrow(slide,degrade,test);
table(slide,[["Model","raw","aug","res","fft"],["SVM","—","ใช้","ใช้","ใช้"],["ResNet / ViT","ใช้","ใช้","ใช้","ใช้"],["CLIP","ใช้","—","ใช้","ใช้"]],800,265,416,290,[152,66,66,66,66],16);
text(slide,"Method scope","SVM aug ใช้ feature จากภาพที่ผ่าน JPEG/blur",800,580,415,65,16,false,C.muted);

slide=page("FFT สรุปร่องรอยตามความถี่ของภาพ","คำนวณแยกช่องสี แล้วใช้ภาพ spectrum หรือ radial profile","Preprocessing / FFT",[
  "รูปด้านซ้ายเป็นภาพต้นฉบับเดียวกับภาพ spectrum ด้านข้าง",
  "fft_radial เฉลี่ย log magnitude ข้ามช่องสีและตามวงรัศมี ได้ 23 ค่า",
  "วงรัศมีเกิน 16 ครอบคลุมบางทิศบริเวณมุม spectrum และการเฉลี่ยทำให้ข้อมูลทิศทางหายไป",
  "ภาพ spectrum ใช้สเกลคงที่ตลอดทุก split ตาม README"
],["preprocess/__init__.py spectrum, fft_image, fft_radial","data/cifake_split.npz clean idx 891"],"ภาพต้นฉบับกับ spectrum ด้านซ้าย วางกราฟเส้นด้านล่าง และคำอธิบายด้านขวา");
await picture(slide,"original",64,230,205,205);
await picture(slide,"fft",330,230,205,205);
text(slide,"Image label","ภาพต้นฉบับ",64,438,220,40,16);
text(slide,"Image label","FFT spectrum",330,438,250,40,16);
chart(slide,"scatter",[],[{name:"Radial profile",xValues:assets.radial.map((_,i)=>i),values:assets.radial,
  line:{style:"solid",fill:C.teal,width:2},marker:{symbol:"circle",size:3,fill:C.teal}}],
  {left:64,top:485,width:570,height:165},{
    scatterOptions:{style:"lineWithMarkers"},hasLegend:false,
    xAxis:{min:0,max:22,majorUnit:4,textStyle:{typeface:FONT,fontSize:"11pt"}},
    yAxis:{min:0,max:Math.ceil(Math.max(...assets.radial)/2)*2,textStyle:{typeface:FONT,fontSize:"11pt"},
      majorGridlines:{style:"solid",fill:C.line,width:1}}});
text(slide,"Panel heading","ภาพสำหรับโมเดล",720,250,495,50,23,true);
text(slide,"FFT image explanation","log(1 + |FFT|) และ fftshift\nสเกลคงที่เป็น uint8 RGB 32×32",720,310,495,100,20);
text(slide,"Panel heading","Feature สำหรับ A",720,445,495,50,23,true);
text(slide,"FFT feature explanation","เฉลี่ยช่องสีและวงรัศมี 0–22\nได้เวกเตอร์ float32 จำนวน 23 ค่า",720,505,495,110,20);

slide=page("Residual เน้นความต่างระหว่างพิกเซลข้างเคียง","ใช้ Laplacian แบบคงที่ แยกช่อง R, G และ B","Preprocessing / Residual",[
  "แผนที่ residual เก็บเครื่องหมายบวกและลบก่อนแปลงเป็นภาพ",
  "residual_image ใช้ round((r+1020)/8) จึงมี residual ศูนย์เป็นเทา 128",
  "residual_stats ให้ mean absolute, standard deviation และ percentile 90 ของค่าสัมบูรณ์ต่อช่องสี รวม 9 ค่า",
  "ตัวกรองตอบสนองต่อขอบวัตถุด้วย จึงต้องระวังการอธิบายว่าสัญญาณทั้งหมดเป็น noise"
],["preprocess/__init__.py noise_residual, residual_image, residual_stats","data/cifake_split.npz clean idx 891"],"วางภาพก่อนหลังคู่กันทางซ้าย ด้านขวาเป็น kernel และรายการสถิติ");
await picture(slide,"original",64,250,240,240);
await picture(slide,"residual",360,250,240,240);
text(slide,"Image label","ภาพต้นฉบับ",64,510,240,45,17);
text(slide,"Image label","Residual แบบ uint8",360,510,270,45,17);
text(slide,"Residual note","ขอบวัตถุและ noise ต่างทำให้ตัวกรองตอบสนองได้",64,585,560,65,18,false,C.muted);
text(slide,"Panel heading","High-pass kernel",745,240,450,50,23,true);
text(slide,"Kernel","  0   −1    0\n −1    4   −1\n  0   −1    0",745,310,410,150,25,false,C.teal);
text(slide,"Panel heading","Feature สำหรับ SVM",745,495,450,45,23,true);
text(slide,"Residual statistics","Mean absolute, Std\nและ P90 ของค่าสัมบูรณ์\nแยก R/G/B รวม 9 ค่า",745,550,460,105,18);

slide=page("JPEG และ blur ใช้ทดสอบความทนทาน","ทุกภาพตัวอย่างมาจากต้นฉบับเดียวกัน และแปลงก่อน resize","Preprocessing / JPEG และ blur",[
  "สร้าง JPEG quality 90/70/50 และ blur sigma 0.5/1.0/1.5 จาก clean test ต้นฉบับในแต่ละรอบ",
  "ชุดทดสอบตายตัวเก็บภาพลำดับเดิมและ label เดิม ครบ 20,000 ภาพต่อไฟล์",
  "RandomJpegBlur สำหรับฝึกของ A/B/C สุ่ม JPEG 50–95 และ blur 0–1.5 อย่างละโอกาส 0.5 ส่วน CLIP ใช้ test แบบตายตัว"
],["preprocess/__init__.py jpeg, blur, RandomJpegBlur","preprocess/run.py all-test"],"ใช้กริดสี่คอลัมน์สองแถว แถวบน JPEG แถวล่าง blur แสดงพารามิเตอร์ใต้ภาพ");
for(const [i,name] of ["original","jpeg_90","jpeg_70","jpeg_50"].entries()) {
  await picture(slide,name,64+i*294,230,220,170);
  text(slide,"JPEG label",["Original","JPEG Q90","JPEG Q70","JPEG Q50"][i],64+i*294,405,220,40,17,false,C.ink,"center");
}
text(slide,"Blur introduction","Gaussian blur\nσ มีหน่วยเป็นพิกเซล\nของภาพ 32×32",64,500,245,130,19,false,C.muted);
for(const [i,sigma] of [0.5,1.0,1.5].entries()) {
  await picture(slide,"blur_"+sigma.toFixed(1),358+i*294,465,220,170);
  text(slide,"Blur label","Blur σ "+sigma.toFixed(1),358+i*294,637,220,32,16,false,C.ink,"center");
}

slide=page("CLIP เปรียบเทียบภาพกับข้อความสองฝั่ง","ViT-B/32 น้ำหนัก OpenAI และตรึงน้ำหนักตลอดการทดลอง","Model / CLIP",[
  "ภาพ raw/res/fft ผ่าน resize 224×224 แบบ bicubic และ normalization ของ CLIP ก่อนเข้า image encoder",
  "ข้อความ REAL และ FAKE ผ่าน tokenizer และ text encoder",
  "normalize เวกเตอร์ให้ยาวหนึ่งหน่วย แล้วคำนวณ cosine similarity คูณ logit scale และ softmax สองฝั่ง",
  "เก็บค่าฝั่ง FAKE เป็น y_score และตัดสินที่ threshold 0.5"
],[sourcePaper,"clip_zeroshot/run.py scores"],"วาดเส้นทางภาพและข้อความสองแถว แล้วเชื่อมเข้าการเทียบความคล้ายและคะแนน");
let imageInput=box(slide,"ภาพ raw / res / fft\n32×32 RGB",64,255,245,90);
let imageEncoder=box(slide,"Image encoder\nresize 224 และ normalize",390,255,285,90);
let textInput=box(slide,"ข้อความ REAL / FAKE",64,455,245,90);
let textEncoder=box(slide,"Text encoder",390,455,285,90);
let similarity=box(slide,"Cosine\nsimilarity",770,355,190,105);
let probability=box(slide,"Softmax\nคะแนน FAKE",1030,355,190,105);
arrow(slide,imageInput,imageEncoder);arrow(slide,textInput,textEncoder);
arrow(slide,imageEncoder,similarity);arrow(slide,textEncoder,similarity);arrow(slide,similarity,probability);
text(slide,"Threshold","y_score ≥ 0.5 จัดเป็น FAKE",770,560,450,70,23,true,C.teal);

slide=page("เลือก prompt จาก validation ก่อนประเมิน test","ใช้ raw validation 10,000 ภาพ แล้วล็อกข้อความคู่เดียวกับทุกเงื่อนไข","Experiment / Protocol",[
  "ลอง prompt สามคู่ เกณฑ์เลือกคือ accuracy ที่ threshold 0.5 หากเสมอใช้คู่แรกตามลำดับในโค้ด",
  "คู่ที่เลือกได้ accuracy 54.47% บน validation",
  "ข้อความคู่ที่สามคือ a natural photograph of an object และ a synthetic image of an object",
  "ประเมิน 3 เงื่อนไข × 9 test sets เป็น 27 CSV รวม 450,000 คำทำนาย"
],["clip_zeroshot/prompts.json","clip_zeroshot/run.py select/evaluate"],"ซ้ายเป็นกราฟ validation สามคู่ ขวาแสดงคู่ข้อความที่เลือกและจำนวนการทดลอง");
chart(slide,"bar",["คู่ 1","คู่ 2","คู่ 3"],[{name:"Validation accuracy",values:[0.5024,0.5001,0.5447],
  fill:C.teal,valuesFormatCode:"0.00%"}],{left:64,top:245,width:600,height:350},{
  barOptions:{direction:"column",grouping:"clustered",gapWidth:100},
  yAxis:{min:0,max:0.7,majorUnit:0.1,numberFormatCode:"0%",textStyle:{typeface:FONT,fontSize:"14pt"},
    majorGridlines:{style:"solid",fill:C.line,width:1}},
  dataLabels:{showValue:true,position:"outEnd",numberFormatCode:"0.00%",numberFormatSourceLinked:false,
    textStyle:{typeface:FONT,fontSize:"17pt"}}});
text(slide,"Panel heading","Prompt ที่เลือก",730,245,480,45,23,true);
text(slide,"Selected prompts","REAL\na natural photograph of an object\n\nFAKE\na synthetic image of an object",730,310,480,235,18);
text(slide,"Evaluation size","3 เงื่อนไข × 9 test sets\n27 CSV",730,580,480,70,23,true,C.teal);

slide=page("CLIP raw ตรวจพบ FAKE เพียง 14.42%","ผล clean test 20,000 ภาพ ที่ threshold 0.5 และ FAKE เป็น positive class","Results / Clean test",[
  "Accuracy ของ raw สูงกว่าอีกสองแบบ แต่ตรวจพบภาพ FAKE เพียง 1,442 จาก 10,000 ภาพ",
  "raw มี FN 8,558 และ FP 570 บน clean test",
  "res และ fft ทาย FAKE เกือบทุกภาพ จึงมี recall และ F1 สูงควบคู่กับ false positive สูง",
  "รายงานทุก metric ร่วมกันเพื่ออธิบายพฤติกรรมของโมเดล"
],["clip_zeroshot/metrics.csv rows clean","results/clip_*__clean.csv"],"ใช้ตาราง metric เต็มความกว้าง และวางข้อสังเกตสองฝั่งใต้ตาราง");
const cleanValues=[["Input","Accuracy","Precision","Recall","F1","AUC"]];
for(const condition of ["raw","res","fft"]) cleanValues.push([condition,
  ...["accuracy","precision","recall","f1"].map(k=>(Math.round(metric(condition,"clean",k)*10000)/100).toFixed(2)+"%"),
  metric(condition,"clean","auc").toFixed(3)]);
table(slide,cleanValues,64,250,1152,245,[170,195,195,195,195,202],19);
text(slide,"Panel heading","raw พลาดภาพ FAKE 8,558 ภาพ",64,545,540,50,22,true,C.teal);
text(slide,"Clean limitation","จาก FAKE ทั้งหมด 10,000 ภาพ",64,600,540,45,19,false,C.muted);
text(slide,"Panel heading","res / fft ทาย FAKE เกือบทุกภาพ",690,545,525,50,22,true,C.orange);
text(slide,"Metric interpretation","อ่าน Recall และ F1 ร่วมกับ False Positive",690,600,525,45,18,false,C.muted);

slide=page("AUC บน JPEG และ blur","แสดงทุกเงื่อนไขบนชุดทดสอบที่เสื่อมคุณภาพ ชุดละ 20,000 ภาพ","Results / Robustness",[
  "แกนตั้งเป็น AUC ช่วง 0 ถึง 1 ทั้งสองกราฟ",
  "JPEG Q50 ทำให้ AUC ของ raw ลดเหลือ 0.5493 ส่วน clean อยู่ที่ 0.6018",
  "blur sigma 1.0 ให้ accuracy ของ raw 55.90% แต่ AUC 0.6005 ใกล้ clean แสดงว่า accuracy กับการจัดอันดับคะแนนเปลี่ยนได้ต่างกัน",
  "สรุปเฉพาะ CLIP ในการตั้งค่านี้ และใช้การเปรียบเทียบกับโมเดลอื่นในตารางรวมของทีมภายหลัง"
],["clip_zeroshot/metrics.csv rows jpeg_* and blur_*"],"วางกราฟเส้นคู่กัน ใช้สีเงื่อนไขเดียวกันและแกน AUC เท่ากัน");
for(const [j,[heading,categories,testsets]] of [["JPEG",["Q90","Q70","Q50"],["jpeg_q90","jpeg_q70","jpeg_q50"]],
  ["Gaussian blur",["σ 0.5","σ 1.0","σ 1.5"],["blur_s0.5","blur_s1.0","blur_s1.5"]]].entries()) {
  text(slide,"Panel heading",heading,64+j*600,230,550,45,23,true);
  chart(slide,"line",categories,["raw","res","fft"].map(condition=>({
    name:condition,values:testsets.map(set=>metric(condition,set,"auc")),
    line:{style:"solid",fill:colors[condition],width:3},marker:{symbol:"circle",size:6,fill:colors[condition]}})),
    {left:64+j*600,top:290,width:550,height:350});
}

slide=page("ผล OtherGen เปลี่ยนมากเมื่อเปลี่ยนชุด REAL","สองชุดใช้ภาพ FAKE เดียวกัน และมี REAL/FAKE อย่างละ 2,500 ภาพ","Results / Generalization",[
  "ตรวจ array แล้วว่าภาพ FAKE ของ OtherGen A และ B เหมือนกันตามลำดับ",
  "raw มี accuracy 75.12% บน A และ 51.42% บน B",
  "FAKE recall ของ raw เท่ากัน 55.96% ส่วน REAL ที่ทายเป็น FAKE เพิ่มจาก 143 เป็น 1,328 ภาพ",
  "ความต่างระหว่างสองชุดในการทดลองนี้อยู่ฝั่ง REAL จึงต้องวิเคราะห์แหล่งภาพจริงประกอบการอ้าง generalization"
],["clip_zeroshot/metrics.csv rows othergen_a/b","data/test_othergen_a.npz","data/test_othergen_b.npz"],"กราฟแท่งกลุ่มด้านซ้าย ด้านขวาแยกสองประเด็นเรื่อง FAKE กับ REAL");
chart(slide,"bar",["OtherGen A","OtherGen B"],["raw","res","fft"].map(condition=>({
  name:condition,values:["othergen_a","othergen_b"].map(set=>metric(condition,set,"accuracy")),
  fill:colors[condition],valuesFormatCode:"0.00%"})),{left:64,top:250,width:690,height:390},{
  barOptions:{direction:"column",grouping:"clustered",gapWidth:100},
  yAxis:{min:0,max:1,majorUnit:0.2,numberFormatCode:"0%",textStyle:{typeface:FONT,fontSize:"14pt"},
    majorGridlines:{style:"solid",fill:C.line,width:1}},
  dataLabels:{showValue:true,position:"outEnd",numberFormatCode:"0.0%",numberFormatSourceLinked:false,
    textStyle:{typeface:FONT,fontSize:"14pt"}}});
text(slide,"Panel heading","FAKE Recall เท่ากัน",800,255,410,45,22,true,C.teal);
text(slide,"Fake recall","55.96% ทั้ง A และ B",800,315,410,65,25,true);
text(slide,"Panel heading","REAL ที่ทายเป็น FAKE",800,435,410,50,22,true,C.orange);
text(slide,"False positives","A   143 / 2,500\nB   1,328 / 2,500",800,495,410,110,23);

slide=page("ตัวอย่างคำทำนายของ CLIP raw","ตัวอย่างเบื้องต้นจาก clean test เลือกด้วย seed 42 ภายในกลุ่ม FAKE","Analysis / ตัวอย่างภาพ",[
  "ภาพซ้ายสุ่มจาก FAKE ที่ CLIP raw ทายถูก ภาพขวาสุ่มจาก FAKE ที่ทายผิด",
  "ทั้งสองภาพมีคำตอบจริงเป็น FAKE คะแนนแสดง softmax ฝั่ง FAKE ที่ threshold 0.5",
  "เมื่อได้ CSV ของ A ให้เลือกภาพใหม่จากกลุ่ม CLIP ถูก/SVM ผิด และกลุ่มที่พลาดตามเกณฑ์แผน v4 แล้วเติมคำทำนายของ SVM",
  "รูปแบบสองคอลัมน์นี้เป็นตัวอย่างการวางภาพสำหรับ analysis ส่วนเปรียบเทียบ baseline ยังต้องเติม"
],["results/clip_raw__clean.csv","data/cifake_split.npz","AI_Image_Detection_Project_Plan_2.md §5"],"สองภาพขนาดเท่ากัน แสดง idx เฉลย คำทำนาย และคะแนนใต้ภาพทั้งคู่");
for(const [i,entry] of assets.cases.entries()) {
  const x=64+i*610;
  await picture(slide,"case_"+entry.kind,x,240,280,280);
  text(slide,"Panel heading",entry.kind==="correct"?"CLIP ทายถูก":"CLIP ทายพลาด",x+310,245,230,50,21,true,i===0?C.teal:C.orange);
  text(slide,"Case labels","idx "+entry.idx+"\nเฉลย FAKE\nทำนาย "+entry.predicted+"\nคะแนน FAKE "+entry.score.toFixed(3),x+310,320,230,180,18);
}
text(slide,"Review note","[รอผล SVM ของ A เพื่อเลือกภาพและเติมการเปรียบเทียบตามเกณฑ์ v4]",64,650,1150,24,10.5,false,C.red);

slide=page("ข้อค้นพบและขอบเขตของผลทดลอง","CLIP ViT-B/32 น้ำหนัก OpenAI พร้อม prompt ที่เลือกจาก raw validation","Analysis / ข้อจำกัด",[
  "raw ให้ผลดีที่สุดในสามเงื่อนไขบน clean test แต่ยังมี FAKE recall ต่ำ",
  "res/fft ให้ accuracy ใกล้ 50% และมีพฤติกรรมทาย FAKE เกือบทั้งหมด",
  "ผล OtherGen แสดงว่าต้องพิจารณาทั้งฝั่งภาพสร้างและฝั่งภาพจริง",
  "ภาพเล็กและความต่างจากข้อมูล pretraining เป็นสมมติฐานอธิบายผล ต้องทดสอบเพิ่มเติมเพื่อระบุสาเหตุ",
  "นำผล CLIP ไปเทียบ baseline/CNN/ViT ในตารางของทีม และรายงานการเลือก prompt กับ threshold 0.5 ให้ครบ"
],["clip_zeroshot/metrics.csv","clip_zeroshot/prompts.json","preprocess/README.md"],"ใช้หัวข้อสั้นสามคอลัมน์และแถวข้อจำกัดด้านล่าง วางรายละเอียดไว้ในโน้ต");
for(const [i,[heading,body,color]] of [
  ["raw","Clean accuracy 54.36%\nFAKE Recall 14.42%",C.teal],
  ["res / fft","Accuracy ประมาณ 50%\nทาย FAKE เกือบทุกภาพ",C.orange],
  ["OtherGen","A ได้ 75.12%\nB ได้ 51.42%",C.purple]
].entries()) {
  const x=64+i*397;
  text(slide,"Panel heading",heading,x,260,350,55,25,true,color);
  text(slide,"Finding",body,x,340,350,155,22);
}
text(slide,"Limitation","ภาพต้นทางมีเพียง 32×32 พิกเซล\nทดลอง prompt 3 คู่ และใช้ threshold 0.5",64,520,1150,85,21,false,C.muted);
text(slide,"Hypothesis","ภาพ residual/FFT อาจต่างจากข้อมูลที่ CLIP เคยเห็นมาก เป็นสมมติฐานที่ต้องทดสอบต่อ",64,615,1150,45,17,false,C.muted);

await fs.writeFile(path.join(build,"outline.json"),JSON.stringify(outline,null,2));
for(const [i,current] of presentation.slides.items.entries()) {
  const png=await presentation.export({slide:current,format:"png",scale:1});
  await fs.writeFile(path.join(out,"previews",String(i+1).padStart(2,"0")+".png"),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(build,"candidate.pptx");
const final=path.join(out,"Member_D_Canva_Example.pptx");
await(await PresentationFile.exportPptx(presentation)).save(candidate);
const sk="C:/Users/User/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations";
const runtime="C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1205-1369-0_26.1205.1369.0_x64__3k8sg7r9htsxt/dependencies";
execFileSync(runtime+"/python/python.exe",[path.join(build,"annotate_workbooks.py")],{stdio:"inherit"});
execFileSync(runtime+"/python/python.exe",[path.join(build,"sync_chart_cache.py")],{stdio:"inherit"});
const sourcedCandidate=path.join(build,"candidate-ready.pptx");
const chartSources={
  "ppt/slides/charts/chart1.xml":"CIFAKE X_test[891], FFT radial profile from preprocess. 23 bins, float values in .build/assets.json. Values rounded to 12 significant digits for chart storage."
};
try {
  await finalizePresentation({
    workspaceDir:root,candidatePath:sourcedCandidate,finalPath:final,
    pythonExecutable:runtime+"/python/python.exe",
    integrityValidatorPath:sk+"/container_tools/inspect_presentation_package_integrity.py",
    layoutValidatorPath:sk+"/container_tools/inspect_presentation_layout_geometry.py",
    layoutArgs:["--expected-slide-size-emu","12192000,6858000","--require-data-issue-slide","12",
      "--require-native-table-slide","3","--require-native-table-slide","9"],
    requiredNativeChartOwnerSlides:[4,8,10,11],requiredNativeTableOwnerSlides:[3,9],
    requestedContentSlideCount:12,fontPolicy:{basis:"design",families:[FONT]},
    materializeLiteralChartWorkbooks:true,chartSources,
    verifyArtifactToolImport:true,receiptPath:path.join(build,"validation.json")
  });
} catch(error) {
  if(error.code!=="EPERM" || error.syscall!=="link") throw error;
  await fs.copyFile(sourcedCandidate,final,fs.constants.COPYFILE_EXCL);
  const hash=async p=>crypto.createHash("sha256").update(await fs.readFile(p)).digest("hex");
  if(await hash(sourcedCandidate)!==await hash(final)) throw Error("Copy hash mismatch");
  await fs.writeFile(path.join(build,"publication.json"),JSON.stringify({
    note:"Finalizer completed validation and import, then sandbox blocked hardlink publication. Published by byte-identical copy.",
    sha256:await hash(final)},null,2));
}
console.log(final);
