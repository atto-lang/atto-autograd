// Bounded build-time AD for a closed scalar DAG. Emits Atto; never executes the graph.
// Separate from the runtime TapeF64 API. Finite dyadic guest qualification only.
const MAX_NODES=32, MAX_INPUTS=12;
function requireThat(x,msg){if(!x)throw new TypeError(msg);}
function literal(x){
  requireThat(typeof x==='number'&&Number.isFinite(x),'finite constant required');
  const s=Object.is(x,-0)?'-0.0':String(x);
  requireThat(/^-?\d+(?:\.\d+)?$/.test(s),'constant outside portable decimal spelling');
  return s.includes('.')?s:s+'.0';
}
export function emitScalarAD(inputCount,nodes){
  requireThat(Number.isInteger(inputCount)&&inputCount>=1&&inputCount<=MAX_INPUTS,'input count');
  requireThat(Array.isArray(nodes)&&nodes.length>=1&&nodes.length<=MAX_NODES,'node count');
  function ref(j,i){requireThat(Number.isInteger(j)&&j>=0&&j<i,'non-topological operand');return j;}
  const normalized=Array.from(nodes,(n,i)=>{
    requireThat(n&&typeof n==='object'&&!Array.isArray(n),'node object');
    const shape={input:['op','index'],constant:['op','value'],add:['op','a','b'],mul:['op','a','b'],relu:['op','a'],stop:['op','a']};
    const keys=Object.hasOwn(shape,n.op)&&shape[n.op];
    requireThat(keys&&Object.keys(n).length===keys.length&&keys.every(k=>Object.hasOwn(n,k)),'closed node schema');
    switch(n.op){
      case 'input': requireThat(Number.isInteger(n.index)&&n.index>=0&&n.index<inputCount,'input index');return {op:n.op,index:n.index};
      case 'constant': return {op:n.op,value:literal(n.value)};
      case 'add':case 'mul':return {op:n.op,a:ref(n.a,i),b:ref(n.b,i)};
      case 'relu':case 'stop':return {op:n.op,a:ref(n.a,i)};
    }
  });
  const inputs=Array.from({length:inputCount},(_,i)=>'float x'+i);
  const dirs=Array.from({length:inputCount},(_,i)=>'float d'+i);
  const end=normalized.length-1;
  const v=i=>'v'+i,t=i=>'t'+i,g=i=>'g'+i;
  const stmt=(name,expr)=>'    val float '+name+' = '+expr+';';
  function primal(n){
    switch(n.op){
      case 'input':return 'x'+n.index;
      case 'constant':return n.value;
      case 'add':return v(n.a)+' + '+v(n.b);
      case 'mul':return v(n.a)+' * '+v(n.b);
      case 'relu':return 'ad_relu('+v(n.a)+')';
      case 'stop':return v(n.a);
    }
  }
  function tangent(n){
    switch(n.op){
      case 'input':return 'd'+n.index;
      case 'constant':case 'stop':return '0.0';
      case 'add':return t(n.a)+' + '+t(n.b);
      case 'mul':return '('+t(n.a)+' * '+v(n.b)+') + ('+v(n.a)+' * '+t(n.b)+')';
      case 'relu':return 'ad_gate('+v(n.a)+', '+t(n.a)+')';
    }
  }
  const forward=normalized.map((n,i)=>stmt(v(i),primal(n)));
  const jvp=normalized.flatMap((n,i)=>[stmt(v(i),primal(n)),stmt(t(i),tangent(n))]);
  // Reverse-topological propagation. Multiple edges into one parent (including
  // x*x) are appended separately; fan-out contributions are summed exactly once.
  const inbound=normalized.map(()=>[]);
  inbound[end].push('1.0');
  const reverse=[];
  for(let i=end;i>=0;i--){
    const n=normalized[i];
    if(!inbound[i].length)continue; // never evaluate 0 * dead/nonfinite operands
    reverse.push(stmt(g(i),inbound[i].join(' + ')));
    switch(n.op){
      case 'add':inbound[n.a].push(g(i));inbound[n.b].push(g(i));break;
      case 'mul':inbound[n.a].push(g(i)+' * '+v(n.b));inbound[n.b].push(g(i)+' * '+v(n.a));break;
      case 'relu':inbound[n.a].push('ad_gate('+v(n.a)+', '+g(i)+')');break;
    }
  }
  function fn(name,args,body,result){return 'pub fnc '+name+'('+args.join(', ')+'): float {\n'+body.join('\n')+'\n    return '+result+';\n}\n';}
  const header='fnc ad_relu(float x): float { if x > 0.0 then return x; fi return 0.0; }\n'+
      'fnc ad_gate(float x, float seed): float { if x > 0.0 then return seed; fi return 0.0; }\n';
  let out=header+fn('ad_value',inputs,forward,v(end))+fn('ad_jvp',[...inputs,...dirs],jvp,t(end));
  for(let j=0;j<inputCount;j++){
    const uses=normalized.flatMap((n,i)=>n.op==='input'&&n.index===j&&inbound[i].length?[g(i)]:[]);
    out+=fn('ad_grad_'+j,inputs,[...forward,...reverse],uses.join(' + ')||'0.0');
  }
  return out;
}
