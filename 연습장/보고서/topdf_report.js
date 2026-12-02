const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(); const p = await b.newPage();
  await p.goto('file://' + __dirname + '/FDI_Final_Team04_Report_초안.html', { waitUntil: 'networkidle' });
  await p.evaluate(() => document.fonts.ready);
  await p.pdf({ path: __dirname + '/FDI_Final_Team04_Report_초안.pdf', format: 'A4', printBackground: true,
    displayHeaderFooter: true, headerTemplate: '<div style="width:100%;text-align:right;font-size:7px;color:#B04A3A;padding-right:18mm;">초안 · 노란 칸은 test 이후 채움 · 분홍 칸은 확인 필요</div>',
    footerTemplate: '<div style="width:100%;text-align:center;font-size:8px;color:#888;"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
    margin: { top: '18mm', bottom: '18mm', left: '20mm', right: '20mm' } });
  await b.close(); })();
