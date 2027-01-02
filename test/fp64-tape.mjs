import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

// This module runs from atto-autograd against an explicit atto-tensor checkout.
const guest=await import(pathToFileURL(resolve(process.argv[4],'tests/fp64-guest.mjs')));
const {run,training,kernel,model,cleanup,target}=guest;
const tape=readFileSync('src/fp64_tape.atto','utf8');
const train=readFileSync('examples/xor_tape.atto','utf8');
const zeros=model.slice(0,model.indexOf('fnc sgd_step('));
const source=kernel+'\n'+zeros+'\n'+tape+'\n';
try{
  // Compile only the tape trainer and the borrowed tensor kernels.
  assert.ok(zeros.includes('fnc zeros(') && !zeros.includes('train_xor'));
  assert.doesNotMatch(tape,/\bnew\b|\.add\(|\b(?:alloc|std)\./);
  for(const seed of [3,31]){
    const program=training(seed,zeros+'\n'+tape+'\n'+train,'train_xor_ad');
    run(program,42);
    if(seed===3)for(const [before,after] of [
      ['g * (2.0 * x)','g * (1.0 * x)'],
      ['grad[index] + amount','amount'],
      ['0.125 * gradient[i]','0.0 * gradient[i]']
    ]){
      const mutant=program.replace(before,after);
      assert.notEqual(mutant,program);
      run(mutant,7);
    }
  }
  run(source+readFileSync('test/fp64_tape_edges.atto','utf8'),42);
  run(source+`
pub fnc main(): int {
  val t = [5,0,-1,1,0,1];
  val s = [1.0];
  val a = [1.0,0.0];
  val b = zeros(1);
  if fp64_tape_vjp(t,1,s,borrow! a,borrow! a,borrow! b,borrow! s) do return 1; fi
  return 42;
}`,'E_BORROW');
  assert.equal(guest.executed,6);
  assert.equal(guest.rejected,1);
  console.log('FP64_TAPE_'+target.toUpperCase()+'_PASS seeds=2 gradients=264 updates=264 predictions=8 mutants=3 ownership_rejections=1');
}finally{cleanup();}
