const video = document.getElementById('video');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const audioPlayer = document.getElementById('audioPlayer');

let stream = null;
let sending = false;
let intervalId = null;

async function startCamera(){
  stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
  video.srcObject = stream;
}

async function stopCamera(){
  if(stream){
    stream.getTracks().forEach(t=>t.stop());
    stream = null;
    video.srcObject = null;
  }
  if(intervalId) clearInterval(intervalId);
  sending = false;
}

async function captureFrame(){
  if(!video) return null;
  const canvas = document.createElement('canvas');
  canvas.width = 224; canvas.height = 224;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.8);
}

async function sendFrame(){
  if(!sending) return;
  const b64 = await captureFrame();
  try{
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({image: b64})
    });
    const j = await res.json();
    if(j.audio_en && j.audio_kn){
      // play English then Kannada
      audioPlayer.src = j.audio_en;
      audioPlayer.play();
      audioPlayer.onended = () => {
        if(j.audio_kn) {
          audioPlayer.src = j.audio_kn;
          audioPlayer.play();
        }
      }
    } else if(j.audio_en){
      audioPlayer.src = j.audio_en;
      audioPlayer.play();
    }
  }catch(e){
    console.error(e);
  }
}

startBtn.onclick = async () => {
  await startCamera();
  if(!sending){
    sending = true;
    intervalId = setInterval(sendFrame, 1500); // send every 1.5s
  }
};
stopBtn.onclick = async () => {
  await stopCamera();
};
