<?php
// Stores one participant's results as a JSON file in results/ (not web-readable, see results/.htaccess).
// On failure the answer names the step that failed ("error"), so that check.html can show it.
header('Content-Type: application/json');
header('Cache-Control: no-store');
function fail($code, $why) { http_response_code($code); echo json_encode(['ok' => false, 'error' => $why]); exit; }
if ($_SERVER['REQUEST_METHOD'] !== 'POST') fail(405, 'method');
$raw = file_get_contents('php://input', false, null, 0, 400000);
if ($raw === false || strlen($raw) < 20) fail(400, 'empty_body');
if (strlen($raw) >= 400000) fail(400, 'too_large');
$data = json_decode($raw, true);
if (!is_array($data) || !isset($data['participant']) || !isset($data['trials']) || !is_array($data['trials'])) fail(400, 'bad_json');
$id = preg_replace('/[^a-f0-9]/', '', (string)$data['participant']);
if (strlen($id) < 8) fail(400, 'bad_id');
$dir = __DIR__ . '/results';
if (!is_dir($dir) && !@mkdir($dir, 0750, true)) fail(500, 'results_missing_and_cannot_create');
if (!is_writable($dir)) fail(500, 'results_not_writable');
if (!empty($data['selftest'])) {                       // check.html: write and delete a test file, keep nothing
  $t = $dir . '/.selftest_' . substr($id, 0, 16);
  $ok = @file_put_contents($t, '{}', LOCK_EX);
  if ($ok === false) fail(500, 'write_failed');
  @unlink($t);
  echo json_encode(['ok' => true, 'selftest' => true]); exit;
}
$file = $dir . '/' . gmdate('Ymd_His') . '_' . substr($id, 0, 16) . '.json';
$data['received'] = gmdate('c');
$ok = @file_put_contents($file, json_encode($data, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE), LOCK_EX);
if ($ok === false) fail(500, 'write_failed');
echo '{"ok":true}';
