// Google Apps Script behind the study. See README.md for the setup.
function sheet_() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  return ss.getSheetByName("responses") || ss.insertSheet("responses");
}

function doPost(e) {  // One row per rated image.
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);  // Two participants may finish at the same time.
  try {
    const s = JSON.parse(e.postData.contents), sh = sheet_();
    if (sh.getLastRow() === 0) sh.appendRow(["time", "participant", "batch", "item", "order", "realism", "label", "seconds"]);
    const rows = s.trials.map(t => [new Date(), s.participant, s.profile.batch, t.item, t.order, t.realism, t.label, (t.t_end - t.t_start) / 1000]);
    if (rows.length) sh.getRange(sh.getLastRow() + 1, 1, rows.length, rows[0].length).setValues(rows);
    // Besample completion code = bnum * bkey. The key is a script property (BESAMPLE_BKEY), it is never in the repository or on the page.
    const bs = s.besample, key = PropertiesService.getScriptProperties().getProperty("BESAMPLE_BKEY");
    const code = bs && bs.bnum && key && rows.length >= 23 ? String(Number(bs.bnum) * Number(key)) : "";
    return ContentService.createTextOutput(JSON.stringify({ ok: true, code })).setMimeType(ContentService.MimeType.JSON);
  } finally { lock.releaseLock(); }
}

function doGet() {  // Number of answers per image, used to balance the batches.
  const sh = sheet_(), n = sh.getLastRow(), counts = {};
  if (n > 1) sh.getRange(2, 4, n - 1, 1).getValues().forEach(r => counts[r[0]] = (counts[r[0]] || 0) + 1);
  return ContentService.createTextOutput(JSON.stringify(counts)).setMimeType(ContentService.MimeType.JSON);
}
