// Exact composition of a repeated finite-state action, retaining the final
// state and number of accepted decisions. BigInt counts serialize as decimals.
export function buildPowers(table,action,bits=40){
  if(!Number.isInteger(action)||action<0||action>=table[0].length||!Number.isInteger(bits)||bits<1||bits>53)throw Error('invalid powers');
  const levels=[table.map(row=>{const [o,t]=row[action];return [t,o===2?1n:0n];})];
  for(let k=1;k<bits;k++){
    const prev=levels[k-1];levels.push(prev.map(([t,n])=>[prev[t][0],n+prev[t][1]]));
  }
  return levels;
}
export function checkPowers(table,action,levels){
  let checks=0;
  for(let k=0;k<levels.length;k++){
    if(levels[k].length!==table.length)throw Error('invalid power size');
    for(let s=0;s<table.length;s++){
      const [t,n]=levels[k][s];
      if(k===0){const [out,next]=table[s][action];if(t!==next||n!==(out===2?1n:0n))throw Error('base mismatch');}
      else{const [a,b]=levels[k-1][s],[c,d]=levels[k-1][a];if(t!==c||n!==b+d)throw Error('composition mismatch');}
      checks++;
    }
  }
  return checks;
}
export function jump(levels,initial,count){
  if(typeof count!=='bigint'||count<0n||count>=1n<<BigInt(levels.length)||!Number.isInteger(initial)||initial<0||initial>=levels[0].length)throw Error('invalid jump');
  let s=initial,n=0n,reads=0;
  for(let k=0;count;k++,count>>=1n)if(count&1n){const [t,a]=levels[k][s];s=t;n+=a;reads++;}
  return {state:s,accepted:n.toString(),lookups:reads};
}
