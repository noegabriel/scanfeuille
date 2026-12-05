// Minimal PDF writer: one JPEG per page, A4 width, the page's own aspect ratio (no margins, like a scanner).
const A4_WIDTH = 595.2;   // points (210 mm)

export async function buildPDF(pages, title = 'Scan') {
  const enc = new TextEncoder();
  const parts = [];
  const offsets = [];
  let size = 0;
  const push = chunk => { const b = typeof chunk === 'string' ? enc.encode(chunk) : chunk; parts.push(b); size += b.length; };
  const obj = (n, body) => { offsets[n] = size; push(`${n} 0 obj\n`); body(); push('\nendobj\n'); };

  const jpegs = await Promise.all(pages.map(async p => new Uint8Array(await p.blob.arrayBuffer())));
  const n = pages.length;
  // 1 catalog, 2 pages, 3 info, then per page: page, content, image
  const pageObj = i => 4 + i * 3;

  push('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n');
  obj(1, () => push('<< /Type /Catalog /Pages 2 0 R >>'));
  obj(2, () => push(`<< /Type /Pages /Count ${n} /Kids [${pages.map((_, i) => `${pageObj(i)} 0 R`).join(' ')}] >>`));
  const d = new Date(), pad = v => String(v).padStart(2, '0');
  const date = `D:${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  obj(3, () => push(`<< /Creator (ScanFeuille Web) /Producer (ScanFeuille Web) /Title (${title.replace(/[()\\]/g, '')}) /CreationDate (${date}) >>`));

  pages.forEach((p, i) => {
    const h = +(A4_WIDTH * p.height / Math.max(p.width, 1)).toFixed(2);
    const P = pageObj(i);
    obj(P, () => push(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${A4_WIDTH} ${h}] ` +
                      `/Resources << /XObject << /Im0 ${P + 2} 0 R >> >> /Contents ${P + 1} 0 R >>`));
    const content = `q ${A4_WIDTH} 0 0 ${h} 0 0 cm /Im0 Do Q`;
    obj(P + 1, () => push(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`));
    obj(P + 2, () => {
      push(`<< /Type /XObject /Subtype /Image /Width ${p.width} /Height ${p.height} /ColorSpace /DeviceRGB ` +
           `/BitsPerComponent 8 /Filter /DCTDecode /Length ${jpegs[i].length} >>\nstream\n`);
      push(jpegs[i]);
      push('\nendstream');
    });
  });

  const count = 4 + n * 3;
  const xref = size;
  let table = `xref\n0 ${count}\n0000000000 65535 f \n`;
  for (let i = 1; i < count; i++) table += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  push(table);
  push(`trailer\n<< /Size ${count} /Root 1 0 R /Info 3 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(parts, { type: 'application/pdf' });
}

export function pdfFileName(d = new Date()) {
  const pad = v => String(v).padStart(2, '0');
  return `Scan ${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} à ${pad(d.getHours())}.${pad(d.getMinutes())}.${pad(d.getSeconds())}.pdf`;
}
