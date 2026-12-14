const fs=require('fs'),katex=require('katex');
let src=fs.readFileSync('note.src.html','utf8');
let n=0;
src=src.replace(/\\\[([\s\S]+?)\\\]/g,(m,t)=>{n++;return '<div class="eq">'+katex.renderToString(t,{displayMode:true,throwOnError:true,strict:'ignore'})+'</div>'});
src=src.replace(/\\\(([\s\S]+?)\\\)/g,(m,t)=>{n++;return katex.renderToString(t,{displayMode:false,throwOnError:true,strict:'ignore'})});
const d='node_modules/katex/dist/';
let kcss=fs.readFileSync(d+'katex.min.css','utf8').replace(/@font-face\{[^}]*\}/g,m=>{
  const w=m.match(/url\((fonts\/[^)]+?\.woff2)\)/);if(!w)return '';
  const fam=m.match(/font-family:([^;}]+)/)[1],st=m.match(/font-style:([^;}]+)/),wt=m.match(/font-weight:([^;}]+)/);
  return `@font-face{font-family:${fam};src:url(data:font/woff2;base64,${fs.readFileSync(d+w[1]).toString('base64')}) format("woff2");${st?'font-style:'+st[1]+';':''}${wt?'font-weight:'+wt[1]+';':''}}`});
const css=fs.readFileSync('style.css','utf8');
const plotly=fs.readFileSync('node_modules/plotly.js-dist-min/plotly.min.js','utf8');
const data=fs.readFileSync('data.json','utf8');
const charts=fs.readFileSync('charts.js','utf8');
const out=`<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Where hedge P&amp;L comes from — Greek and smile attribution of SPY hedges — v1</title>
<style>${kcss}</style><style>${css}</style></head><body><main class="doc">${src}</main>
<script>${plotly}</script><script>const DATA=${data};</script><script>${charts}</script></body></html>`;
fs.writeFileSync(process.argv[2],out);
console.log('formulas',n,'bytes',out.length);
