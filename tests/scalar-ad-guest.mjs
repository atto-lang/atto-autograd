import assert from 'node:assert/strict';
import {emitScalarAD} from '../tools/scalar-ad-v1.mjs';
import {readFileSync,writeFileSync,mkdtempSync,rmSync,existsSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {join,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {pathToFileURL} from 'node:url';
const [mode,exe]=process.argv.slice(2);
assert.ok(['llvm','wasm','js'].includes(mode));
const js=mode==='js'?await import(pathToFileURL(resolve(exe)).href):null;
const work=mkdtempSync(join(tmpdir(),'atto-ad-'));
let seq=0,executions=0,checks=0;
function invoke(bin,args){
 const p=spawnSync(bin,args,{encoding:'utf8',timeout:60000,maxBuffer:4*1024*1024});
 assert.ifError(p.error);assert.equal(p.signal,null);assert.notEqual(p.status,null);return p;
}
function compile(s){
 const id=seq++,src=join(work,'case'+id+'.atto'),out=join(work,'case'+id+(mode==='llvm'?'.ll':'.wasm'));
 writeFileSync(src,s);
 return {p:invoke(resolve(exe),[src,'-o',out,...(mode==='llvm'?['--emit-llvm']:[])]),out};
}
async function execute(s,want){
 if(js){
  const code=js.compileProgramV2(s);
  const guest=await import('data:text/javascript;charset=utf-8,'+encodeURIComponent(code)+'#'+(++seq));
  assert.equal(guest.main(),BigInt(want));executions++;return;
 }
 const {p,out}=compile(s);assert.equal(p.status,0,p.stderr);
 if(mode==='wasm'){
  const bytes=readFileSync(out);assert.ok(WebAssembly.validate(bytes));
  const mod=new WebAssembly.Module(bytes);assert.deepEqual(WebAssembly.Module.imports(mod),[]);
  const g=new WebAssembly.Instance(mod,{});assert.equal(g.exports.main(),BigInt(want));if(g.exports.panic_code)assert.equal(g.exports.panic_code.value,0);executions++;
 }else for(const opt of ['-O0','-O2']){
  const bin=out+opt,cc=invoke('clang',['-Wno-override-module',opt,'-x','ir',out,'-o',bin]);assert.equal(cc.status,0,cc.stderr);
  const g=invoke(bin,[]);assert.equal(g.status,want,g.stderr);assert.equal(g.stdout,'');executions++;
 }
}
function literal(n){return Number.isInteger(n)?n+'.0':String(n)}
function fixture(code,cases,wrong=false){
 const body=cases.map(([expr,want],i)=>'    if '+expr+' neq '+literal(want+(wrong&&i===0?1:0))+' then return 7; fi').join('\n');
 return code+'\npub fnc main(): int {\n'+body+'\n    return 42;\n}\n';
}
const graph=[{op:'input',index:0},{op:'input',index:1},{op:'mul',a:0,b:1},{op:'mul',a:0,b:0},{op:'add',a:2,b:3},{op:'relu',a:4},{op:'mul',a:5,b:1},{op:'stop',a:2},{op:'add',a:6,b:7}];
const code=emitScalarAD(2,graph),cases=[];
for(const x of [-2,-1,0,1,2])for(const y of [-2,-1,0,1,2]){
 const a=x*y+x*x,h=Math.max(0,a),active=a>0?1:0;
 const gx=active*y*(y+2*x),gy=h+active*y*x;
 const args=[x,y].map(literal).join(', ');
 cases.push(['ad_value('+args+')',h*y+x*y],['ad_grad_0('+args+')',gx],['ad_grad_1('+args+')',gy]);
 for(const [dx,dy] of [[1,0],[0,1],[-0.5,0.25]])cases.push(['ad_jvp('+args+', '+literal(dx)+', '+literal(dy)+')',gx*dx+gy*dy]);
 // Stop-gradient has a frozen primal contribution; central differences of
 // that surrogate (away from the ReLU kink) independently validate the VJP.
 if(a!==0){
   const f=(u,v)=>Math.max(0,u*v+u*u)*v+x*y;
   const e=1/1024;
   assert.ok(Math.abs((f(x+e,y)-f(x-e,y))/(2*e)-gx)<1e-5);
   assert.ok(Math.abs((f(x,y+e)-f(x,y-e))/(2*e)-gy)<1e-5);
 }
}
// Build the complete sample-loss DAG without handwritten parameter derivatives.
function xorTraining(){
 const graph=Array.from({length:12},(_,index)=>({op:'input',index}));
 const op=(op,a,b)=>{graph.push(b===undefined?{op,a}:{op,a,b});return graph.length-1;};
 const constant=value=>{graph.push({op:'constant',value});return graph.length-1;};
 const h1=op('relu',op('add',op('add',op('mul',0,9),op('mul',1,10)),2));
 const h2=op('relu',op('add',op('add',op('mul',3,9),op('mul',4,10)),5));
 const prediction=op('add',op('add',op('mul',6,h1),op('mul',7,h2)),8);
 const residual=op('add',prediction,op('mul',11,constant(-1)));
 op('mul',residual,residual);
 assert.equal(graph.length,30);
 const code=emitScalarAD(12,graph);
 const names=['a','b','c','d','e','f','p','q','z'];
 const params=names.map(x=>'float '+x).join(', '),args=names.join(', ');
 const samples=[[0,0,0],[0,1,1],[1,0,1],[1,1,0]];
 const sample=(lane,inputs)=>'ad_grad_'+lane+'('+args+', '+inputs.map(literal).join(', ')+')';
 const batch='fnc xor_batch_grad(int lane, '+params+'): float {\n'+names.map((_,i)=>{
  const a=samples.map(s=>sample(i,s));
  return 'if lane eq '+i+' then return 0.25*(('+a[0]+' + '+a[1]+') + ('+a[2]+' + '+a[3]+')); fi';
 }).join('\n')+'\nreturn 0.0;\n}\n';
 // Independent forward oracle; training derivatives are entirely graph-generated.
 const predict='fnc xor_predict(float x, float y, '+params+'): float { return p * ad_relu(a*x+b*y+c) + q * ad_relu(d*x+e*y+f) + z; }\n';
 const init=[0.5,-0.5,-0.125,-0.5,0.5,-0.125,0.5,0.5,0.125];
 const first=[0.54296875,-0.5,-0.08203125,-0.5,0.54296875,-0.08203125,0.5322265625,0.5322265625,0.265625];
 let body=['val float rate = 0.25;',...names.map((n,i)=>'val float '+n+'0 = '+literal(init[i])+';')];
 for(let epoch=1;epoch<=3;epoch++){
  const prev=names.map(n=>n+(epoch-1)).join(', ');
  for(let i=0;i<9;i++)body.push('val float '+names[i]+epoch+' = '+names[i]+(epoch-1)+' - rate * xor_batch_grad('+i+', '+prev+');');
 }
 for(let i=0;i<9;i++){
  body.push('if '+names[i]+'1 neq '+literal(first[i])+' then return 7; fi');
  body.push('if '+names[i]+'3 eq '+names[i]+'0 then return 8; fi');
 }
 const final=names.map(n=>n+'3').join(', ');
 samples.forEach(([x,y,target],i)=>body.push('val float out'+i+' = xor_predict('+literal(x)+', '+literal(y)+', '+final+') - '+literal(target)+';'));
 body.push('val float loss = 0.25*((out0*out0 + out1*out1) + (out2*out2 + out3*out3));');
 body.push('if !(loss >= 0.0 && loss < 0.13) then return 9; fi');
 body.push('if !(out0 < 0.5 && out0 > -0.5 && out1 > -0.5 && out1 < 0.5 && out2 > -0.5 && out2 < 0.5 && out3 < 0.5 && out3 > -0.5) then return 10; fi');
 body.push('return 42;');
 return code+batch+predict+'pub fnc main(): int {\n'+body.join('\n')+'\n}\n';
}
try{
 // 150 exact cases across primal, reverse components and directional JVP.
 checks+=cases.length;await execute(fixture(code,cases),42);
 await execute(fixture(code,cases,true),7);
 // Remove one repeated-edge reverse contribution in a standalone square DAG.
 const square=emitScalarAD(1,[{op:'input',index:0},{op:'mul',a:0,b:0}]);
 const sqcases=[['ad_value(3.0)',9],['ad_grad_0(3.0)',6],['ad_jvp(3.0, 2.0)',12]];
 checks+=sqcases.length;await execute(fixture(square,sqcases),42);
 const mutant=square.replace('g1 * v0 + g1 * v0','g1 * v0');assert.notEqual(mutant,square);
 await execute(fixture(mutant,sqcases),7);
 // Distinct input nodes referring to the same parameter must also accumulate.
 const repeat=emitScalarAD(1,[{op:'input',index:0},{op:'input',index:0},{op:'add',a:0,b:1}]);
 const rc=[['ad_value(-2.0)',-4],['ad_grad_0(-2.0)',2],['ad_jvp(-2.0, 3.0)',6]];
 checks+=rc.length;await execute(fixture(repeat,rc),42);
 for(const bad of [
  [1,[{op:'mul',a:0,b:0}]],
  [1,[{op:'input',index:1}]],
  [1,[{op:'constant',value:Infinity}]],
  [1,[{op:'constant',value:'0.0; return 7;'}]],
  [1,[{op:'input',index:0,extra:1}]],
  [1,[{op:'eval',a:0}]],
  [1,Array.from({length:33},()=>({op:'input',index:0}))],
  [13,[{op:'input',index:0}]],
  [1,Array(1)]
 ])assert.throws(()=>emitScalarAD(...bad),TypeError);
 const train=xorTraining();
 await execute(train,42);
 const ascent=train.replace('val float rate = 0.25;','val float rate = -0.25;');
 assert.notEqual(ascent,train);await execute(ascent,7);
 const bad='pub fnc main(): int { val int n = 1; set n <- 2; return 42; }';
 if(js)assert.throws(()=>js.compileProgramV2(bad));else{const {p,out}=compile(bad);assert.notEqual(p.status,0);assert.ok(!existsSync(out));}
 console.log('ATTO_SCALAR_AD_PASS mode='+mode+' checks='+checks+' executions='+executions+' wrong_oracle=1 repeated_edge_mutant=1 invalid_graphs=9 immutable_reject=1 xor_epochs=3 xor_parameters=9 ascent_reject=1');
}finally{rmSync(work,{recursive:true,force:true});}
