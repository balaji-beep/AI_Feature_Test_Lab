/**
* Reusable Promptfoo assertions for the FastAPI RAG /ask endpoint.  
*
* CommonJS exports (use with file://...:functionName):
*   - checkContract  → structural / integrity checks on every response
*   - checkGolden    → compare response to per-test expected_* variables
*
* Each function returns a GradingResult: { pass, score, reason }.
*
* Example YAML:
*   assert:
*     - type: javascript
*       value: file://evals/assertions/rag_assertions.js:checkContract
*     - type: javascript
*       value: file://evals/assertions/rag_assertions.js:checkGolden
*/

'use strict';

/** Allowed AskResponse.status values from the FastAPI schema. */
const VALID_STATUSES = new Set(['answered', 'insufficient_context']);

/** Top-level fields required on every AskResponse. */
const REQUIRED_FIELDS = [
 'question',
 'top_k',
 'status',
 'answer',
 'sources',
 'retrieved_chunks',
 'answer_model',
 'elapsed_ms',
];

/**
* Parse provider output into an object.
* Supports both a JSON string (e.g. after JSON.stringify transform)
* and an already-parsed object.
*/
function parseOutput(output) {
 if (output !== null && typeof output === 'object' && !Array.isArray(output)) {
   return { ok: true, data: output };
 }
 if (typeof output !== 'string') {
   return {
     ok: false,
     error: `Expected JSON string or object, got ${typeof output}`,
   };
 }
 try {
   const data = JSON.parse(output);
   if (data === null || typeof data !== 'object' || Array.isArray(data)) {
     return { ok: false, error: 'Parsed JSON must be a non-null object' };
   }
   return { ok: true, data };
 } catch (err) {
   return { ok: false, error: `Invalid JSON: ${err.message}` };
 }
}

/** Build a structured Promptfoo GradingResult. */
function result(pass, score, reason) {
 return { pass: Boolean(pass), score: Number(score), reason: String(reason) };
}

/**
* Contract assertion: validate schema + RAG integrity rules.
*
* Checks:
*   1. Response is valid JSON matching the AskResponse shape
*   2. answer is a non-empty string
*   3. status is "answered" or "insufficient_context"
*   4. retrieved_chunks is a well-formed array (length ≤ top_k)
*   5. elapsed_ms is a finite number ≥ 0 (processing time present)
*   6. Citation integrity: every sources[] entry maps to a retrieved chunk
*   7. insufficient_context responses must not cite sources
*
* @param {string|object} output
* @param {object} [_context]
* @returns {{ pass: boolean, score: number, reason: string }}
*/
function checkContract(output, _context) {
 const parsed = parseOutput(output);
 if (!parsed.ok) {
   return result(false, 0, `Contract parse failed: ${parsed.error}`);
 }
 const data = parsed.data;
 const failures = [];

 // --- 1) Schema: required fields + basic types ---
 for (const field of REQUIRED_FIELDS) {
   if (!(field in data)) {
     failures.push(`missing required field "${field}"`);
   }
 }

 if (typeof data.question !== 'string') {
   failures.push('question must be a string');
 }
 if (typeof data.top_k !== 'number' || !Number.isInteger(data.top_k) || data.top_k < 1) {
   failures.push('top_k must be an integer >= 1');
 }
 if (typeof data.answer_model !== 'string' || data.answer_model.trim().length === 0) {
   failures.push('answer_model must be a non-empty string');
 }
 if (!Array.isArray(data.sources)) {
   failures.push('sources must be an array');
 }
 if (!Array.isArray(data.retrieved_chunks)) {
   failures.push('retrieved_chunks must be an array');
 }

 // --- 2) Non-empty answer ---
 if (typeof data.answer !== 'string' || data.answer.trim().length === 0) {
   failures.push('answer must be a non-empty string');
 }

 // --- 3) Valid status ---
 if (typeof data.status !== 'string' || !VALID_STATUSES.has(data.status)) {
   failures.push(
     `status must be one of [${[...VALID_STATUSES].join(', ')}]; got ${JSON.stringify(data.status)}`
   );
 }

 // --- 4) Retrieval results shape ---
 if (Array.isArray(data.retrieved_chunks)) {
   if (
     typeof data.top_k === 'number' &&
     Number.isInteger(data.top_k) &&
     data.retrieved_chunks.length > data.top_k
   ) {
     failures.push(
       `retrieved_chunks length (${data.retrieved_chunks.length}) exceeds top_k (${data.top_k})`
     );
   }

   data.retrieved_chunks.forEach((chunk, index) => {
     if (!chunk || typeof chunk !== 'object') {
       failures.push(`retrieved_chunks[${index}] must be an object`);
       return;
     }
     if (typeof chunk.chunk_id !== 'string' && typeof chunk.chunk_id !== 'number') {
       failures.push(`retrieved_chunks[${index}].chunk_id must be a string or number`);
     }
     if (typeof chunk.source !== 'string' || chunk.source.trim().length === 0) {
       failures.push(`retrieved_chunks[${index}].source must be a non-empty string`);
     }
     if (typeof chunk.text !== 'string') {
       failures.push(`retrieved_chunks[${index}].text must be a string`);
     }
     if (typeof chunk.rank !== 'number' || !Number.isFinite(chunk.rank)) {
       failures.push(`retrieved_chunks[${index}].rank must be a finite number`);
     }
   });

   // An "answered" response should have retrieved at least one chunk.
   if (data.status === 'answered' && data.retrieved_chunks.length === 0) {
     failures.push('status "answered" requires at least one retrieved_chunks entry');
   }
 }

 // --- 5) Processing time ---
 if (typeof data.elapsed_ms !== 'number' || !Number.isFinite(data.elapsed_ms) || data.elapsed_ms < 0) {
   failures.push('elapsed_ms must be a finite number >= 0');
 }

 // --- 6) Citation integrity (sources ↔ retrieved_chunks) ---
 const chunkIds = new Set();
 if (Array.isArray(data.retrieved_chunks)) {
   for (const chunk of data.retrieved_chunks) {
     if (chunk && (typeof chunk.chunk_id === 'string' || typeof chunk.chunk_id === 'number')) {
       chunkIds.add(String(chunk.chunk_id));
     }
   }
 }

 if (Array.isArray(data.sources)) {
   data.sources.forEach((src, index) => {
     if (!src || typeof src !== 'object') {
       failures.push(`sources[${index}] must be an object`);
       return;
     }
     if (typeof src.chunk_id !== 'string' && typeof src.chunk_id !== 'number') {
       failures.push(`sources[${index}].chunk_id must be a string or number`);
       return;
     }
     if (typeof src.source !== 'string' || src.source.trim().length === 0) {
       failures.push(`sources[${index}].source must be a non-empty string`);
     }
     const id = String(src.chunk_id);
     if (!chunkIds.has(id)) {
       failures.push(
         `citation integrity: sources[${index}].chunk_id "${id}" not found in retrieved_chunks`
       );
     }
   });
 }

 // --- 7) insufficient_context must not cite sources ---
 if (data.status === 'insufficient_context' && Array.isArray(data.sources) && data.sources.length > 0) {
   failures.push(
     `insufficient_context must not contain cited sources (got ${data.sources.length})`
   );
 }

 if (failures.length > 0) {
   const totalChecks = 7;
   const score = Math.max(0, (totalChecks - Math.min(failures.length, totalChecks)) / totalChecks);
   return result(false, score, `Contract failed (${failures.length}): ${failures.join('; ')}`);
 }

 return result(
   true,
   1,
   `Contract passed: status=${data.status}, chunks=${data.retrieved_chunks.length}, sources=${data.sources.length}, elapsed_ms=${data.elapsed_ms}`
 );
}

/**
* Golden assertion: compare response to expected_* test variables.
*
* Reads from context.vars (optional keys — only provided keys are checked):
*   - expected_status  → must equal response.status
*   - expected_pattern → RegExp (string or /pattern/flags) tested against answer
*   - expected_source  → at least one sources[].source must equal this value
*
* If none of the three variables are set, the assertion fails with a clear reason
* (avoids silent "always pass" misconfiguration).
*
* @param {string|object} output
* @param {object} context
* @returns {{ pass: boolean, score: number, reason: string }}
*/
function checkGolden(output, context) {
 const parsed = parseOutput(output);
 if (!parsed.ok) {
   return result(false, 0, `Golden parse failed: ${parsed.error}`);
 }
 const data = parsed.data;
 const vars = (context && context.vars) || {};

 const hasStatus = Object.prototype.hasOwnProperty.call(vars, 'expected_status');
 const hasPattern = Object.prototype.hasOwnProperty.call(vars, 'expected_pattern');
 const hasSource = Object.prototype.hasOwnProperty.call(vars, 'expected_source');

 if (!hasStatus && !hasPattern && !hasSource) {
   return result(
     false,
     0,
     'Golden misconfigured: set at least one of expected_status, expected_pattern, expected_source'
   );
 }

 const checks = [];
 const failures = [];

 // --- expected_status ---
 if (hasStatus) {
   checks.push('expected_status');
   const expected = String(vars.expected_status);
   if (data.status !== expected) {
     failures.push(`expected_status="${expected}" but got "${data.status}"`);
   }
 }

 // --- expected_pattern (regex against answer) ---
 if (hasPattern) {
   checks.push('expected_pattern');
   const raw = vars.expected_pattern;
   let regex;
   try {
     if (raw instanceof RegExp) {
       regex = raw;
     } else {
       const text = String(raw);
       // Support "/pattern/flags" or a plain pattern string.
       const slashForm = text.match(/^\/(.+)\/([gimsuy]*)$/);
       regex = slashForm ? new RegExp(slashForm[1], slashForm[2]) : new RegExp(text, 'i');
     }
   } catch (err) {
     failures.push(`expected_pattern is not a valid regex (${err.message}): ${JSON.stringify(raw)}`);
     regex = null;
   }

   if (regex) {
     const answer = typeof data.answer === 'string' ? data.answer : '';
     if (!regex.test(answer)) {
       failures.push(
         `answer did not match expected_pattern ${regex}: ${JSON.stringify(answer).slice(0, 180)}`
       );
     }
   }
 }

 // --- expected_source (must appear in citations) ---
 if (hasSource) {
   checks.push('expected_source');
   const expectedSource = String(vars.expected_source);
   const sources = Array.isArray(data.sources) ? data.sources : [];
   const cited = sources
     .map((s) => (s && typeof s.source === 'string' ? s.source : null))
     .filter(Boolean);
   if (!cited.includes(expectedSource)) {
     failures.push(
       `expected_source="${expectedSource}" not in citations [${cited.join(', ') || '(none)'}]`
     );
   }
 }

 const total = checks.length;
 const passed = total - failures.length;
 const score = total === 0 ? 0 : passed / total;

 if (failures.length > 0) {
   return result(false, score, `Golden failed (${failures.length}/${total}): ${failures.join('; ')}`);
 }

 return result(true, 1, `Golden passed: checked [${checks.join(', ')}]`);
}

module.exports = {
 checkContract,
 checkGolden,
};
