// ═══════════════════════════════════════════════════════════════════════════
//  AI Medical Report Simplifier — server.js v2.2
//  FIX: HTTP 405 caused by express.static intercepting POST /api/analyze
//       Static middleware moved AFTER all API routes
//       Added CORS preflight (OPTIONS) handler
//       Added explicit method-not-allowed handler
// ═══════════════════════════════════════════════════════════════════════════

require('dotenv').config();
const express   = require('express');
const multer    = require('multer');
const Tesseract = require('tesseract.js');
const fs        = require('fs');
const path      = require('path');
const cors      = require('cors');

const app  = express();
const PORT = process.env.PORT || 3000;

// ── Safe pdf-parse import (has a known crash bug on some Node versions) ───────
let pdfParse = null;
try {
  pdfParse = require('pdf-parse');
  console.log('✅ pdf-parse loaded');
} catch (e) {
  console.warn('⚠️  pdf-parse not available — PDFs will use OCR fallback');
}

// ── Load medical parameters dataset ──────────────────────────────────────────
const DATASET_PATH = path.join(__dirname, 'data', 'medical_parameters.json');
let DATASET = null;

function loadDataset() {
  try {
    const raw = fs.readFileSync(DATASET_PATH, 'utf-8');
    DATASET   = JSON.parse(raw);
    console.log(`✅ Dataset loaded — ${Object.keys(DATASET.parameters).length} parameters`);
  } catch (err) {
    console.error('❌ Dataset load failed:', err.message);
    console.error('   Check that data/medical_parameters.json exists.');
    process.exit(1);
  }
}
loadDataset();

// ════════════════════════════════════════════════════════════════════════════
//  MIDDLEWARE  —  ORDER IS CRITICAL
//  1. CORS must be first (handles preflight OPTIONS before anything else)
//  2. Body parsers
//  3. API routes
//  4. express.static LAST  ← this was causing the 405
// ════════════════════════════════════════════════════════════════════════════

// 1. CORS — allow all origins in dev, lock down in prod
const corsOptions = {
  origin: '*',
  methods: ['GET', 'POST', 'OPTIONS'],
  allowedHeaders: ['Content-Type', 'Authorization'],
  optionsSuccessStatus: 200   // Some browsers send 204 for OPTIONS preflight
};
app.use(cors(corsOptions));

// Handle all OPTIONS preflight requests explicitly
app.options('*', cors(corsOptions));

// 2. Body parsers
app.use(express.json({ limit: '2mb' }));
app.use(express.urlencoded({ extended: true, limit: '2mb' }));

// ── Multer config ─────────────────────────────────────────────────────────────
const UPLOADS_DIR = path.join(__dirname, 'uploads');

const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    try {
      if (!fs.existsSync(UPLOADS_DIR)) fs.mkdirSync(UPLOADS_DIR, { recursive: true });
      cb(null, UPLOADS_DIR);
    } catch (e) {
      cb(e);
    }
  },
  filename: (req, file, cb) => {
    // Sanitize filename — remove special characters that can break paths
    const safe = file.originalname.replace(/[^a-zA-Z0-9.\-_]/g, '_');
    cb(null, `report_${Date.now()}_${safe}`);
  }
});

const ALLOWED_EXTS  = new Set(['jpg','jpeg','png','pdf','tiff','tif','bmp','webp']);
const ALLOWED_MIMES = new Set([
  'image/jpeg','image/jpg','image/png','image/tiff',
  'image/bmp','image/webp','application/pdf'
]);

const upload = multer({
  storage,
  limits: { fileSize: 15 * 1024 * 1024 }, // 15 MB
  fileFilter: (_req, file, cb) => {
    const ext  = path.extname(file.originalname).toLowerCase().replace('.', '');
    if (ALLOWED_EXTS.has(ext) || ALLOWED_MIMES.has(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error(
        `Unsupported file type: "${file.mimetype}". ` +
        `Please upload a JPG, PNG, PDF, TIFF, or BMP file.`
      ));
    }
  }
});

// ── Compile regex patterns from dataset once at startup ───────────────────────
const COMPILED_PATTERNS = {};
for (const [key, param] of Object.entries(DATASET.parameters)) {
  COMPILED_PATTERNS[key] = (param.patterns || []).map(p => {
    const esc = p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return new RegExp(`${esc}[:\\s]+([0-9]+\\.?[0-9]*)`, 'i');
  });
}
console.log(`✅ Compiled ${Object.keys(COMPILED_PATTERNS).length} parameter patterns`);

// ── Helpers ───────────────────────────────────────────────────────────────────
function classifyValue(value, param) {
  const v = parseFloat(value);
  if (isNaN(v)) return 'unknown';
  const { normal, warning } = param.ranges;
  if (v >= normal.min  && v <= normal.max)  return 'normal';
  if (v >= warning.min && v <= warning.max) return 'warning';
  return 'critical';
}

function extractParameters(text) {
  if (!text || typeof text !== 'string') return {};
  const results = {};
  const lines   = text.split('\n');

  for (const [key, param] of Object.entries(DATASET.parameters)) {
    const patterns = COMPILED_PATTERNS[key] || [];
    for (const regex of patterns) {
      let match = text.match(regex);
      if (!match) {
        for (const line of lines) {
          match = line.match(regex);
          if (match) break;
        }
      }
      if (match?.[1]) {
        const value = parseFloat(match[1]);
        if (!isNaN(value) && value > 0 && value < 100000) {
          const status = classifyValue(value, param);
          const isLow  = value < param.ranges.normal.min;
          results[key] = {
            id:                 key,
            label:              param.label,
            short:              param.short  || param.label,
            value,
            unit:               param.unit,
            category:           param.category   || 'Other',
            icon:               param.icon        || '🔬',
            status,
            ranges:             param.ranges,
            description:        param.description || '',
            meaning:            status === 'normal'   ? null
                                : isLow ? (param.low_meaning  || null)
                                        : (param.high_meaning || null),
            tips:               status !== 'normal'
                                ? (isLow ? (param.tips?.low  || []) : (param.tips?.high  || []))
                                : [],
            foods_to_eat:       param.foods_to_eat    || [],
            foods_to_avoid:     param.foods_to_avoid  || [],
            related_conditions: status !== 'normal'
                                ? (isLow ? (param.related_conditions?.low  || [])
                                         : (param.related_conditions?.high || []))
                                : []
          };
          break;
        }
      }
    }
  }
  return results;
}

async function performOCR(filePath) {
  console.log(`[OCR] Starting on: ${path.basename(filePath)}`);
  try {
    const { data: { text, confidence } } = await Tesseract.recognize(
      filePath, 'eng',
      { logger: m => { if (m.status === 'recognizing text') process.stdout.write(`\r[OCR] ${Math.round(m.progress * 100)}%`); } }
    );
    console.log(`\n[OCR] Done — confidence: ${(confidence || 0).toFixed(1)}%`);
    return { text: (text || '').trim(), confidence: confidence || 0 };
  } catch (err) {
    console.error('[OCR] Error:', err.message);
    throw new Error('OCR failed: ' + err.message);
  }
}

async function extractPDFText(filePath) {
  if (!pdfParse) return '';
  try {
    console.log(`[PDF] Parsing: ${path.basename(filePath)}`);
    const data = await pdfParse(fs.readFileSync(filePath), { max: 0 });
    console.log(`[PDF] Extracted ${data.text.length} chars`);
    return (data.text || '').trim();
  } catch (err) {
    console.warn('[PDF] Parse error (falling back to OCR):', err.message);
    return '';
  }
}

async function getAIExplanation(parameters) {
  const apiKey = process.env.ANTHROPIC_API_KEY;
  if (!apiKey || apiKey.startsWith('sk-ant-your')) {
    return generateRuleBasedExplanation(parameters);
  }

  const all = Object.values(parameters);
  if (all.length === 0) return generateRuleBasedExplanation(parameters);

  const lines = all.map(p => `• ${p.label}: ${p.value} ${p.unit} → ${p.status.toUpperCase()}`).join('\n');
  const abnormal = all.filter(p => p.status !== 'normal');
  const abnLines = abnormal.length > 0
    ? abnormal.map(p => `${p.label}: ${p.meaning || 'outside normal range'}`).join('\n')
    : 'None';

  const prompt = `You are a friendly medical report explainer for non-medical patients in India.

BLOOD TEST RESULTS:
${lines}

ABNORMAL VALUES:
${abnLines}

Reply in EXACTLY this format:

OVERALL SUMMARY:
[2-3 plain-English sentences, no jargon, reassuring but honest]

WHAT NEEDS ATTENTION:
[One line per abnormal value. If all normal, write "All values are in the healthy range."]

KEY ACTION ITEMS:
• [Most important step]
• [Second step]
• [Third step]

⚕️ Always consult your doctor before making changes based on these results.`;

  try {
    const controller = new AbortController();
    const tid = setTimeout(() => controller.abort(), 30000);

    const resp = await fetch('https://api.anthropic.com/v1/messages', {
      method:  'POST',
      signal:  controller.signal,
      headers: {
        'Content-Type':      'application/json',
        'x-api-key':         apiKey,
        'anthropic-version': '2023-06-01'
      },
      body: JSON.stringify({
        model:      'claude-sonnet-4-20250514',
        max_tokens: 1024,
        messages:   [{ role: 'user', content: prompt }]
      })
    });
    clearTimeout(tid);

    if (!resp.headers.get('content-type')?.includes('application/json')) {
      console.error('[AI] Non-JSON response');
      return generateRuleBasedExplanation(parameters);
    }

    const data = await resp.json();
    if (!resp.ok) {
      console.error('[AI] API error:', data?.error?.message);
      return generateRuleBasedExplanation(parameters);
    }
    return data?.content?.[0]?.text || generateRuleBasedExplanation(parameters);

  } catch (err) {
    console.error('[AI]', err.name === 'AbortError' ? 'Timeout' : err.message);
    return generateRuleBasedExplanation(parameters);
  }
}

function generateRuleBasedExplanation(parameters) {
  const all      = Object.values(parameters);
  const normal   = all.filter(p => p.status === 'normal');
  const warning  = all.filter(p => p.status === 'warning');
  const critical = all.filter(p => p.status === 'critical');

  if (all.length === 0) {
    return [
      'OVERALL SUMMARY:',
      'No standard blood test parameters were detected in this report.',
      '',
      'WHAT NEEDS ATTENTION:',
      'Unable to read values. Try a clearer photo with good lighting.',
      '',
      'KEY ACTION ITEMS:',
      '• Take a sharp, well-lit photo of the full report page',
      '• Make sure the text is not blurry or cut off',
      '• Try a PDF version if available',
      '',
      '⚕️ Always consult your doctor before making changes based on these results.'
    ].join('\n');
  }

  let out = 'OVERALL SUMMARY:\n';
  if (!critical.length && !warning.length) {
    out += `All ${normal.length} detected parameter(s) are in the healthy range. Your report looks good overall.\n`;
  } else {
    out += `Your report has ${normal.length} normal, ${warning.length} borderline, and ${critical.length} concerning result(s) out of ${all.length} detected. `;
    out += critical.length ? 'Some values need prompt attention.\n' : 'Borderline values are worth monitoring.\n';
  }

  const abnormal = [...critical, ...warning];
  out += '\nWHAT NEEDS ATTENTION:\n';
  if (!abnormal.length) {
    out += 'All values are in the healthy range.\n';
  } else {
    abnormal.forEach(p => {
      const dir = p.value < p.ranges.normal.min ? 'lower' : 'higher';
      out += `• ${p.label} is ${dir} than normal (${p.value} ${p.unit}). ${p.meaning || ''}\n`;
      if (p.tips?.[0]) out += `  → ${p.tips[0]}\n`;
    });
  }

  out += '\nKEY ACTION ITEMS:\n';
  if (critical.length) out += `• 🚨 See your doctor soon about: ${critical.map(p => p.label).join(', ')}\n`;
  if (warning.length)  out += `• ⚠️  Discuss at next visit: ${warning.map(p => p.label).join(', ')}\n`;
  out += '• ✅ Bring this report to your doctor for full interpretation\n';
  out += '\n⚕️ Always consult your doctor before making changes based on these results.';
  return out;
}

function cleanupFile(fp) {
  setTimeout(() => { try { if (fp && fs.existsSync(fp)) fs.unlinkSync(fp); } catch (_) {} }, 15000);
}

function sendError(res, status, msg) {
  // Always JSON — never HTML
  if (!res.headersSent) {
    return res.status(status).json({ success: false, error: msg });
  }
}

// ════════════════════════════════════════════════════════════════════════════
//  API ROUTES   ←  must come BEFORE express.static
// ════════════════════════════════════════════════════════════════════════════

// ── POST /api/analyze ─────────────────────────────────────────────────────────
app.post('/api/analyze',
  // Step A: run multer, catch its errors and return JSON (not HTML)
  (req, res, next) => {
    upload.single('report')(req, res, err => {
      if (err) {
        console.error('[MULTER ERROR]', err.message);
        return sendError(res, err.code === 'LIMIT_FILE_SIZE' ? 413 : 400, err.message);
      }
      next();
    });
  },
  // Step B: main analysis handler
  async (req, res) => {
    if (!req.file) {
      return sendError(res, 400, 'No file received. Please attach a JPG, PNG, or PDF and try again.');
    }

    const filePath = req.file.path;
    const fileExt  = path.extname(req.file.originalname).toLowerCase();

    console.log(`\n${'─'.repeat(56)}`);
    console.log(`[ANALYZE] ${req.file.originalname}  (${(req.file.size / 1024).toFixed(1)} KB)`);

    try {
      // Step 1 — Extract text
      let extractedText  = '';
      let ocrConfidence  = null;
      let extractionMode = '';

      if (fileExt === '.pdf') {
        extractedText  = await extractPDFText(filePath);
        extractionMode = 'PDF text extraction';
        if (extractedText.length < 30) {
          console.log('[PDF] Short text — falling back to OCR');
          const ocr      = await performOCR(filePath);
          extractedText  = ocr.text;
          ocrConfidence  = ocr.confidence;
          extractionMode = 'OCR (scanned PDF)';
        }
      } else {
        const ocr      = await performOCR(filePath);
        extractedText  = ocr.text;
        ocrConfidence  = ocr.confidence;
        extractionMode = 'OCR (image)';
      }

      if (!extractedText || extractedText.trim().length < 5) {
        cleanupFile(filePath);
        return sendError(res, 422,
          'Could not read text from this file. Please try: ' +
          '(1) A clearer photo in better lighting, ' +
          '(2) A higher resolution image, ' +
          '(3) A PDF version of the report.'
        );
      }

      console.log(`[TEXT] ${extractedText.length} chars via ${extractionMode}`);

      // Step 2 — Extract parameters
      const parameters = extractParameters(extractedText);
      console.log(`[PARAMS] ${Object.keys(parameters).length} found`);

      // Step 3 — Group by category
      const byCategory = {};
      for (const [k, p] of Object.entries(parameters)) {
        const cat = p.category || 'Other';
        if (!byCategory[cat]) byCategory[cat] = [];
        byCategory[cat].push({ key: k, ...p });
      }

      // Step 4 — Stats
      const vals  = Object.values(parameters);
      const stats = {
        normal:   vals.filter(p => p.status === 'normal').length,
        warning:  vals.filter(p => p.status === 'warning').length,
        critical: vals.filter(p => p.status === 'critical').length,
        total:    vals.length
      };

      // Step 5 — AI explanation
      let explanation = generateRuleBasedExplanation(parameters);
      try {
        explanation = await getAIExplanation(parameters);
      } catch (e) {
        console.error('[AI fallback]', e.message);
      }

      cleanupFile(filePath);

      // Step 6 — Sanitize and respond
      const safeText = (extractedText || '')
        .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '')
        .substring(0, 1000)
        + (extractedText.length > 1000 ? '\n...[truncated]' : '');

      return res.status(200).json({
        success:        true,
        filename:       req.file.originalname,
        extractionMode,
        ocrConfidence,
        extractedText:  safeText,
        parameters,
        byCategory,
        stats,
        explanation,
        aiEnabled:      !!(process.env.ANTHROPIC_API_KEY && !process.env.ANTHROPIC_API_KEY.startsWith('sk-ant-your')),
        timestamp:      new Date().toISOString()
      });

    } catch (err) {
      console.error('[ROUTE ERROR]', err.stack || err.message);
      cleanupFile(filePath);
      return sendError(res, 500, 'Analysis error: ' + err.message);
    }
  }
);

// ── GET /api/health ───────────────────────────────────────────────────────────
app.get('/api/health', (_req, res) => {
  res.json({
    success:    true,
    status:     'ok',
    version:    '2.2.0',
    parameters: Object.keys(DATASET.parameters).length,
    aiEnabled:  !!(process.env.ANTHROPIC_API_KEY && !process.env.ANTHROPIC_API_KEY.startsWith('sk-ant-your')),
    timestamp:  new Date().toISOString()
  });
});

// ── GET /api/parameters ───────────────────────────────────────────────────────
app.get('/api/parameters', (_req, res) => {
  try {
    res.json({
      success: true,
      count:   Object.keys(DATASET.parameters).length,
      parameters: Object.fromEntries(
        Object.entries(DATASET.parameters).map(([k, v]) => [k, {
          id: v.id, label: v.label, unit: v.unit, category: v.category,
          icon: v.icon, ranges: v.ranges, description: v.description
        }])
      )
    });
  } catch (err) {
    sendError(res, 500, err.message);
  }
});

// ── Catch wrong method on /api/analyze ───────────────────────────────────────
// Prevents 404/405 confusion when browser sends GET to a POST-only route
app.all('/api/analyze', (_req, res) => {
  sendError(res, 405, 'Method not allowed. Use POST /api/analyze with a multipart/form-data file upload.');
});

// ════════════════════════════════════════════════════════════════════════════
//  STATIC FILES  ←  MUST be AFTER all API routes
//  Reason: express.static in older versions returns 405 for POST requests
//          when it matches a file path. Putting it last avoids the clash.
// ════════════════════════════════════════════════════════════════════════════
app.use(express.static(path.join(__dirname, 'public')));

// Fallback: serve index.html for any unmatched GET (SPA support)
app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// Global error handler — always JSON, never HTML
app.use((err, _req, res, _next) => {
  console.error('[GLOBAL ERROR]', err.message);
  sendError(res, 500, err.message || 'Internal server error');
});

// ── Start ─────────────────────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`\n${'═'.repeat(56)}`);
  console.log(`  🏥  AI Medical Report Simplifier  v2.2`);
  console.log(`  🚀  http://localhost:${PORT}`);
  console.log(`  📊  ${Object.keys(DATASET.parameters).length} parameters loaded`);
  const ai = !!(process.env.ANTHROPIC_API_KEY && !process.env.ANTHROPIC_API_KEY.startsWith('sk-ant-your'));
  console.log(`  🤖  AI: ${ai ? '✅ Claude enabled' : '⚠️  Fallback mode  (add ANTHROPIC_API_KEY to .env)'}`);
  console.log(`  📁  Uploads: ${UPLOADS_DIR}`);
  console.log(`${'═'.repeat(56)}\n`);
  console.log('  Test API: http://localhost:' + PORT + '/api/health\n');
});