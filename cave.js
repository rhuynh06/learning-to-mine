// Draw the isometric terrain from back to front.
const terrain = [
  '  23321  ',
  ' 22D1221 ',
  '1210010D1',
  '11000~001',
  '2001~~010',
  '1~00000D1',
  '1~~0R001 ',
  ' 1000011 ',
  '  1111   '
];
const rock = ['#779399','#3c5961','#29434f'];
const ore = ['#73fff3','#08c9c4','#009598'];
const lava = ['#ff8738','#ef4e23','#c63620'];
const robot = ['#ffe582','#ffbb38','#c77a1b'];
function block(x,y,palette,detail) {
  const [top,left,right] = palette;
  let faces = '<path fill="'+top+'" d="M0 -14 28 0 0 14 -28 0Z"/>'+
    '<path fill="'+left+'" d="M-28 0 0 14V42L-28 28Z"/>'+
    '<path fill="'+right+'" d="M28 0 0 14V42L28 28Z"/>';
  if (detail === 'R') {
    faces += '<path fill="#132e3b" d="M-25 7 -3 18V34L-25 23Z"/><path stroke="#8efff2" stroke-width="4" d="M-20 13v6m11 0v6"/><path stroke="#152b30" stroke-width="3" d="M0 0V-16"/><rect x="-4" y="-22" width="8" height="8" fill="#ff603c"/>';
  } else {
    const color = detail === 'D' ? '#c6ffff' : detail === '~' ? '#ffe569' : '#a4bcc1';
    faces += '<path fill="'+color+'" stroke="none" d="M-14 -3l7 -3.5 7 3.5 -7 3.5Z M2 4l9 -4.5 6 3 -9 4.5Z"/>';
    faces += '<path opacity=".36" stroke="none" fill="'+color+'" d="M-23 9l8 4v6l-8 -4Z M-12 22l7 3.5v8l-7 -3.5Z M9 17l10 -5v6l-10 5Z"/>';
  }
  return '<g transform="translate('+x+' '+y+')" stroke="#192f38" stroke-linejoin="round">'+faces+'</g>';
}
let scene = '';
terrain.forEach((row,i) => [...row].forEach((tile,j) => {
  if (tile === ' ') return;
  const x = (j-i)*28, y = (i+j-8)*14+24;
  const height = Number(tile) || 0;
  for (let z=-1; z<=height; z++) {
    scene += block(x,y-28*z,tile === '~' && z === 0 ? lava : rock,tile === '~' && z === 0 ? '~' : '');
  }
  if (tile === 'D' || tile === 'R') {
    if (tile === 'D') scene += '<circle filter="url(#glow)" fill="#41ffeb" opacity=".7" cx="'+x+'" cy="'+(y-18)+'" r="32"/>';
    scene += block(x,y-28,tile === 'D' ? ore : robot,tile);
  }
}));
document.querySelector('#cave').insertAdjacentHTML('beforeend',scene);
