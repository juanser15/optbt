// node index_replica_inline.js in.html out.html  (run with NODE_PATH pointing at node_modules with katex + plotly)
const fs=require('fs'),katex=require('katex'),path=require('path');
let s=fs.readFileSync(process.argv[2],'utf8');let n=0;
s=s.replace(/\\\[([\s\S]+?)\\\]/g,(m,t)=>{n++;return katex.renderToString(t,{displayMode:true,strict:'ignore'})});
s=s.replace(/\\\(([\s\S]+?)\\\)/g,(m,t)=>{n++;return katex.renderToString(t,{displayMode:false,strict:'ignore'})});
const d=path.dirname(require.resolve('katex/dist/katex.min.css'))+'/';
const kcss=fs.readFileSync(d+'katex.min.css','utf8').replace(/@font-face\{[^}]*\}/g,m=>{
  const w=m.match(/url\((fonts\/[^)]+?\.woff2)\)/);if(!w)return '';
  const fam=m.match(/font-family:([^;}]+)/)[1],st=m.match(/font-style:([^;}]+)/),wt=m.match(/font-weight:([^;}]+)/);
  return `@font-face{font-family:${fam};src:url(data:font/woff2;base64,${fs.readFileSync(d+w[1]).toString('base64')}) format("woff2");${st?'font-style:'+st[1]+';':''}${wt?'font-weight:'+wt[1]+';':''}}`});
s=s.replace('/*__KATEX_CSS__*/',()=>kcss).replace('/*__PLOTLY__*/',()=>fs.readFileSync(require.resolve('plotly.js-dist-min/plotly.min.js'),'utf8'));
fs.writeFileSync(process.argv[3],s);console.log('formulas',n,'bytes',s.length);
