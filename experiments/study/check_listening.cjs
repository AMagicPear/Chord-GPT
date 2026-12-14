// DOM behavior check; media loading is stubbed, so this is not a listening test.
const fs=require('fs'),path=require('path'),assert=require('assert');
const {JSDOM,VirtualConsole}=require(path.join(path.resolve(process.argv[2]||'cache/study/listen-check/node_modules'),'jsdom'));
const source=process.argv[3]||'outputs/harmony-study/listen.html';
const output=process.argv[4]||'experiments/results/capacity-study/listening-dom-check.json';
const errors=[],vc=new VirtualConsole();vc.on('jsdomError',e=>errors.push(e.message));
const dom=new JSDOM(fs.readFileSync(source,'utf8'),{
 url:'http://127.0.0.1:8769/outputs/harmony-study/listen.html',runScripts:'dangerously',virtualConsole:vc,
 beforeParse(w){w.HTMLMediaElement.prototype.pause=function(){};w.HTMLMediaElement.prototype.load=function(){};w.HTMLMediaElement.prototype.play=function(){return Promise.resolve()};}
});
const w=dom.window,d=w.document,a=d.querySelector('audio'),data=w.eval('DATA');
assert.equal(d.querySelectorAll('#song option').length,8);
assert.equal(d.querySelectorAll('.timeline').length,data.songs[0].models.length);
assert(d.querySelector('#meta').textContent.includes('6/8'));
assert(d.querySelector('#meta').textContent.includes('16 小节'));
a.dispatchEvent(new w.Event('loadedmetadata'));a.currentTime=3;
d.querySelectorAll('.model')[1].click();a.dispatchEvent(new w.Event('loadedmetadata'));assert.equal(a.currentTime,3);
w.eval('seekModel(2,18)');a.dispatchEvent(new w.Event('loadedmetadata'));assert.equal(a.currentTime,9);
assert.equal(d.querySelectorAll('.model')[2].getAttribute('aria-pressed'),'true');
d.querySelectorAll('.timeline')[2].dispatchEvent(new w.KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}));assert.equal(a.currentTime,9.5);
const select=d.querySelector('#song');select.value='2';select.dispatchEvent(new w.Event('change'));a.dispatchEvent(new w.Event('loadedmetadata'));assert.equal(a.currentTime,0);
assert(d.querySelector('#meta').textContent.includes('4/4'));
w.eval('song={...song,tempo:[{q:0,seconds:0,tempo:500000},{q:1.5,seconds:.75,tempo:1000000}]}');
assert.equal(w.eval('quarterToSeconds(5.5)'),4.75);assert.equal(w.eval('secondsToQuarter(4.75)'),5.5);
assert.deepEqual(errors,[]);
const result={songs:data.songs.length,variants:data.songs.reduce((n,s)=>n+s.models.length,0),
 checks:['initial render','6/8 bar labels','switch preserves playback time','cross-model timeline seeking',
         'keyboard seeking','song changes reset playback','4/4 bar labels','piecewise tempo conversion'],
 script_errors:errors,scope:'DOM simulation with media loading stubbed; not a browser visual or audible playback check'};
fs.writeFileSync(output,JSON.stringify(result,null,2));console.log(JSON.stringify(result));dom.window.close();
