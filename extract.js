/**
 * extract.js — AI Document Extraction for O&G Documents
 *
 * Sends PDF pages as images to Claude API for structured data extraction.
 * Supports: Revenue Statements, Pooling Orders, Spacing Orders, AFEs
 *
 * Usage:
 *   node extract.js <pdf-file> [--type revenue|pooling|spacing|afe]
 *   node extract.js statement.pdf
 *   node extract.js statement.pdf --type revenue
 *   node extract.js pooling-order.pdf --type pooling
 */

require("dotenv").config();
const Anthropic = require("@anthropic-ai/sdk").default;
const fs = require("fs");
const path = require("path");

const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

// ── Document type prompts ───────────────────────────────────────────────────

const PROMPTS = {
  revenue: `You are an expert oil & gas revenue statement parser. Extract ALL properties/wells from this revenue statement page.

For EACH property on the page, return a JSON object with these fields:
- propertyNum: the property number (e.g., "BC003", "12345")
- wellName: the well or lease name
- state: 2-letter state code (e.g., "OK", "TX")
- county: county name
- operator: operator name (from the statement header)
- purchaser: purchaser/payor name
- checkNum: check number
- checkDate: check date (MM/YYYY or MM/DD/YYYY)
- product: product type(s) — OIL, GAS, CONDENSATE, NGL, etc.
- interestType: R (royalty), W (working interest), O (override)
- decimalInterest: decimal interest (e.g., 0.00125000)
- grossValue: gross revenue amount
- netValue: net revenue amount (after deductions)
- volume: production volume
- volumeUnit: unit of measure (MCF, BBL, GAL, etc.)
- productionMonth: production month (MM/YYYY)
- deductions: any deduction amounts and types
- ownerNum: owner/payee number if shown

If a field is not visible on this page, use null.
Return a JSON array of objects. If this page has no property data (e.g., it's a cover page), return [].
Return ONLY valid JSON, no markdown fencing.`,

  pooling: `You are an expert at reading Oklahoma Corporation Commission (OCC) pooling orders. Extract the following from this page:

- caseNumber: the OCC case number (e.g., "CD 202401234")
- orderNumber: the order number
- applicant: the applicant/operator name
- formationsCovered: array of formation names being pooled
- legalDescription: the section, township, range (e.g., "Section 23, T14N, R17W")
- county: county name
- unitSize: unit size in acres
- wellName: proposed well name if shown
- bonusPerAcre: bonus offer per acre
- royaltyRate: royalty rate offered (e.g., "3/16", "1/5")
- electionDeadline: deadline to elect participation
- parties: array of { name, interestType, acres } for listed mineral owners
- effectiveDate: effective date of the order

If a field is not visible on this page, use null.
Return ONLY valid JSON (single object), no markdown fencing.`,

  spacing: `You are an expert at reading Oklahoma Corporation Commission (OCC) spacing orders. Extract:

- caseNumber: OCC case number
- orderNumber: order number
- applicant: applicant/operator name
- legalDescription: section, township, range
- county: county name
- formationsCovered: array of formations
- unitSize: spacing unit size in acres
- wellsPermitted: number of wells permitted
- lateralLength: lateral length if specified
- effectiveDate: effective date
- conditions: any special conditions or restrictions

If a field is not visible on this page, use null.
Return ONLY valid JSON (single object), no markdown fencing.`,

  afe: `You are an expert at reading Authorization for Expenditure (AFE) documents in oil & gas. Extract:

- afeNumber: the AFE number/ID
- wellName: well name
- operator: operator name
- legalDescription: section, township, range
- county: county
- state: state
- proposedDepth: proposed total depth
- formation: target formation
- estimatedCost: total estimated cost
- drillingCost: drilling cost subtotal
- completionCost: completion cost subtotal
- workingInterest: our working interest percentage
- netCost: our net share of the AFE
- spudDate: proposed spud date
- lineItems: array of { description, amount } for major cost categories
- lateralLength: horizontal lateral length if shown

If a field is not visible on this page, use null.
Return ONLY valid JSON (single object), no markdown fencing.`,
};

// ── Auto-detect document type from first page ───────────────────────────────

const AUTO_DETECT_PROMPT = `Look at this document page and classify it as one of:
- "revenue" — a revenue statement, check stub, or royalty/working interest payment detail
- "pooling" — an OCC pooling order or pooling application
- "spacing" — an OCC spacing order or spacing application
- "afe" — an Authorization for Expenditure (AFE) or well cost estimate

Return ONLY the single word (revenue, pooling, spacing, or afe). Nothing else.`;

// ── Core extraction ─────────────────────────────────────────────────────────

async function pdfToImages(pdfPath) {
  const images = [];
  // pdf-to-img is ESM-only, use dynamic import
  const { pdf } = await import("pdf-to-img");
  const doc = await pdf(pdfPath, { scale: 2.0 });
  let pageNum = 0;
  for await (const image of doc) {
    pageNum++;
    images.push({ pageNum, buffer: image });
  }
  return images;
}

async function detectDocType(imageBuffer) {
  const resp = await client.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 20,
    messages: [{
      role: "user",
      content: [
        { type: "image", source: { type: "base64", media_type: "image/png", data: imageBuffer.toString("base64") } },
        { type: "text", text: AUTO_DETECT_PROMPT },
      ],
    }],
  });
  const answer = resp.content[0].text.trim().toLowerCase();
  if (["revenue", "pooling", "spacing", "afe"].includes(answer)) return answer;
  return "revenue"; // fallback
}

async function extractPage(imageBuffer, docType) {
  const prompt = PROMPTS[docType];
  const resp = await client.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 4096,
    messages: [{
      role: "user",
      content: [
        { type: "image", source: { type: "base64", media_type: "image/png", data: imageBuffer.toString("base64") } },
        { type: "text", text: prompt },
      ],
    }],
  });

  const raw = resp.content[0].text.trim();
  try {
    return JSON.parse(raw);
  } catch {
    // Try to extract JSON from the response if wrapped in text
    const jsonMatch = raw.match(/\[[\s\S]*\]/) || raw.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      try { return JSON.parse(jsonMatch[0]); } catch { /* fall through */ }
    }
    console.error("  Warning: Could not parse JSON from page response");
    return { _raw: raw, _parseError: true };
  }
}

// ── Main ────────────────────────────────────────────────────────────────────

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 0) {
    console.log("Usage: node extract.js <pdf-file> [--type revenue|pooling|spacing|afe]");
    console.log("       node extract.js <pdf-file> --pages 1-3");
    console.log("       node extract.js <pdf-file> --output results.json");
    process.exit(1);
  }

  const pdfPath = path.resolve(args[0]);
  if (!fs.existsSync(pdfPath)) {
    console.error("File not found:", pdfPath);
    process.exit(1);
  }

  // Parse flags
  let docType = null;
  let outputPath = null;
  let pageRange = null;

  for (let i = 1; i < args.length; i++) {
    if (args[i] === "--type" && args[i + 1]) { docType = args[++i]; }
    if (args[i] === "--output" && args[i + 1]) { outputPath = args[++i]; }
    if (args[i] === "--pages" && args[i + 1]) { pageRange = args[++i]; }
  }

  // Parse page range (e.g., "1-3" or "1,3,5")
  let pageFilter = null;
  if (pageRange) {
    pageFilter = new Set();
    for (const part of pageRange.split(",")) {
      if (part.includes("-")) {
        const [start, end] = part.split("-").map(Number);
        for (let p = start; p <= end; p++) pageFilter.add(p);
      } else {
        pageFilter.add(Number(part));
      }
    }
  }

  console.log(`\nExtracting: ${path.basename(pdfPath)}`);
  console.log("Converting PDF to images...");

  const images = await pdfToImages(pdfPath);
  console.log(`  ${images.length} page(s) found`);

  // Filter pages if requested
  const pagesToProcess = pageFilter
    ? images.filter(img => pageFilter.has(img.pageNum))
    : images;

  console.log(`  Processing ${pagesToProcess.length} page(s)`);

  // Auto-detect doc type from first page if not specified
  if (!docType) {
    console.log("  Auto-detecting document type...");
    docType = await detectDocType(pagesToProcess[0].buffer);
    console.log(`  Detected: ${docType}`);
  } else {
    console.log(`  Document type: ${docType}`);
  }

  // Extract each page
  const results = [];
  for (const page of pagesToProcess) {
    process.stdout.write(`  Page ${page.pageNum}... `);
    const data = await extractPage(page.buffer, docType);
    const count = Array.isArray(data) ? data.length : 1;
    console.log(`${count} record(s)`);
    results.push({ page: page.pageNum, data });
  }

  // Flatten revenue results (array per page) into single array
  let output;
  if (docType === "revenue") {
    const flat = results.flatMap(r => Array.isArray(r.data) ? r.data : [r.data]);
    output = { docType, sourceFile: path.basename(pdfPath), extractedAt: new Date().toISOString(), recordCount: flat.length, records: flat };
  } else {
    // For orders/AFEs, merge page results
    const merged = results.reduce((acc, r) => {
      if (r.data && !r.data._parseError) Object.assign(acc, r.data);
      return acc;
    }, {});
    output = { docType, sourceFile: path.basename(pdfPath), extractedAt: new Date().toISOString(), data: merged };
  }

  // Output
  const json = JSON.stringify(output, null, 2);

  if (outputPath) {
    fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
    fs.writeFileSync(path.resolve(outputPath), json);
    console.log(`\nResults saved to: ${outputPath}`);
  } else {
    // Default: save to output/ folder
    const outDir = path.join(__dirname, "output");
    fs.mkdirSync(outDir, { recursive: true });
    const outFile = path.join(outDir, path.basename(pdfPath, ".pdf") + ".json");
    fs.writeFileSync(outFile, json);
    console.log(`\nResults saved to: ${outFile}`);
  }

  console.log(`\nSummary:`);
  console.log(`  Type: ${docType}`);
  if (docType === "revenue") {
    console.log(`  Records: ${output.recordCount}`);
    if (output.records.length > 0) {
      const sample = output.records[0];
      console.log(`  Sample: ${sample.wellName || "N/A"} | ${sample.operator || "N/A"} | ${sample.checkNum || "N/A"}`);
    }
  } else {
    console.log(`  Case/AFE: ${output.data.caseNumber || output.data.afeNumber || "N/A"}`);
    console.log(`  Well: ${output.data.wellName || "N/A"}`);
  }
}

main().catch(err => {
  console.error("Error:", err.message);
  process.exit(1);
});