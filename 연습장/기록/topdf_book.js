const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file://' + __dirname + '/4팀_프로젝트_책.html', { waitUntil: 'networkidle', timeout: 180000 });
  await p.evaluate(() => document.fonts.ready);
  await p.pdf({ path: __dirname + '/4팀_프로젝트_책.pdf', format: 'A4', printBackground: true, timeout: 600000,
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="width:100%;text-align:center;font-size:8px;color:#888;"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
    margin: { top: '18mm', bottom: '18mm', left: '18mm', right: '18mm' } });
  await b.close(); })();
