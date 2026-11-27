/**
 * ABHI dead-man's switch, running on Google's servers inside the Gmail account that RECEIVES the heartbeat emails.
 *
 * The PC sends a tiny email with the subject "ABHI-HB" about every 10 minutes while it is healthy. This script runs every 5 minutes and checks:
 *   1. the newest heartbeat is not older than SILENT_MIN minutes (PC off / asleep / offline / watchdog dead), weekdays 08:00-20:30 IST
 *   2. during market hours (09:20-15:35) the newest heartbeat says TRADING_OK (dashboard, Kotak and recorder all fine)
 * If not, it emails you an alert (your Gmail app pushes it to your phone). It repeats every 60 minutes and sends "RECOVERED" when fixed.
 * It only reads emails whose subject is ABHI-HB. Set the project time zone to Asia/Kolkata (Project Settings).
 *
 * Triggers: add a time-driven trigger for  check  every 5 minutes.
 * Tests (run by hand any time):  testAlert  = a plain test email;  testSilentAlert  = pretends the PC went silent and sends the real alert email;
 *                                testHeartbeatsSeen = shows in the execution log how old the newest heartbeat is.
 */
var SILENT_MIN = 25;          // alert if no heartbeat for this long (heartbeats come every ~10 min, so this allows two misses)
var WATCH_FROM = 800;         // watch weekdays from 08:00 ...
var WATCH_TO = 2030;          // ... until 20:30 (outside this the PC may be off on purpose). For a night-time test set WATCH_TO = 2359, then put it back.
var REPEAT_MIN = 60;          // repeat an unresolved alert this often
var ALERT_TO = '';            // empty = this Google account's own address; or put a second address here

function check() { run_(false, SILENT_MIN); }                          // the trigger calls this

function run_(force, silentMin) {
  cleanup_();                                                            // keep Gmail tidy: delete heartbeat emails older than 1 day
  var now = new Date();
  var tz = Session.getScriptTimeZone();
  var dow = Number(Utilities.formatDate(now, tz, 'u'));                  // 1 = Monday ... 7 = Sunday
  var hm = Number(Utilities.formatDate(now, tz, 'HHmm'));
  if (!force && (dow > 5 || hm < WATCH_FROM || hm > WATCH_TO)) { return; }  // only watch weekdays inside the watch hours

  var props = PropertiesService.getScriptProperties();
  var threads = GmailApp.search('subject:ABHI-HB newer_than:2d', 0, 1);
  var problem = null, kind = 'shutdown';
  if (threads.length === 0) {
    problem = 'No heartbeat email found in the last 2 days. The PC has been silent (off, asleep, offline or the watchdog is stopped).';
  } else {
    var msgs = threads[0].getMessages();
    var last = msgs[msgs.length - 1];
    var ageMin = (now.getTime() - last.getDate().getTime()) / 60000;
    var body = last.getPlainBody();
    if (ageMin > silentMin) {
      problem = 'No heartbeat for ' + Math.round(ageMin) + ' minutes (last at ' + Utilities.formatDate(last.getDate(), tz, 'HH:mm') +
                '). The PC is probably off, asleep or has no internet.';
    } else if (hm >= 920 && hm <= 1535 && body.indexOf('TRADING_FAIL') >= 0) {
      kind = 'trading';
      var m = body.match(/detail=(.*)/);
      problem = 'The system is NOT trading: ' + (m ? m[1] : 'a check failed') + ' (heartbeat at ' + Utilities.formatDate(last.getDate(), tz, 'HH:mm') + ').';
    }
  }

  var active = props.getProperty('active') === '1';
  var lastSent = Number(props.getProperty('lastSent') || 0);
  var to = ALERT_TO || Session.getActiveUser().getEmail();
  if (problem) {
    if (force || !active || now.getTime() - lastSent > REPEAT_MIN * 60000) {
      GmailApp.sendEmail(to, (kind === 'shutdown' ? '[ABHI ALERT] PC SHUTDOWN or OFFLINE - trading system is not running' : '[ABHI ALERT] System NOT trading - check dashboard, Kotak, recorder') + (force ? ' (TEST)' : ''),
        (force ? 'THIS IS A TEST of the alert path. ' : '') + problem + '\n\nChecked at ' + Utilities.formatDate(now, tz, 'dd MMM HH:mm') + ' by the Google-side watchdog.');
      if (!force) {
        props.setProperty('lastSent', String(now.getTime()));
        props.setProperty('active', '1');
      }
    }
  } else if (active) {
    GmailApp.sendEmail(to, '[ABHI OK] RECOVERED: heartbeats are back', 'Heartbeats are arriving again and the system reports trading OK. Checked at ' + Utilities.formatDate(now, tz, 'dd MMM HH:mm') + '.');
    props.setProperty('active', '0');
  }
}

/** Deletes heartbeat emails (subject ABHI-HB) older than 1 day. The newest ones are always kept, so the check below can still see them. */
function cleanup_() {
  var old = GmailApp.search('subject:ABHI-HB older_than:1d', 0, 100);
  for (var i = 0; i < old.length; i++) { old[i].moveToTrash(); }
}

/** Plain test email: proves permissions and delivery to your phone. */
function testAlert() {
  var to = ALERT_TO || Session.getActiveUser().getEmail();
  GmailApp.sendEmail(to, '[ABHI TEST] Google-side watchdog test', 'If you can read this on your phone, the Gmail-only alert works.');
}

/** Pretends the PC has been silent for more than 0 minutes and sends the REAL alert email (marked TEST). Does not change the alert state. */
function testSilentAlert() { run_(true, 0); }

/** Writes to the execution log how old the newest heartbeat is, so you can see heartbeats are arriving. */
function testHeartbeatsSeen() {
  var threads = GmailApp.search('subject:ABHI-HB newer_than:2d', 0, 1);
  if (threads.length === 0) { Logger.log('NO heartbeat emails found in the last 2 days'); return; }
  var msgs = threads[0].getMessages();
  var last = msgs[msgs.length - 1];
  Logger.log('Newest heartbeat: ' + last.getDate() + ' (' + Math.round((new Date().getTime() - last.getDate().getTime()) / 60000) + ' minutes ago); heartbeats in this thread: ' + msgs.length);
  Logger.log('Status line: ' + (last.getPlainBody().match(/status=(\w+)/) || ['', '?'])[1]);
}

/** Run this ONCE: creates the 5-minute timer that runs check(). Running it again is safe (it replaces any old timer). */
function installTrigger() {
  var all = ScriptApp.getProjectTriggers();
  for (var i = 0; i < all.length; i++) {
    if (all[i].getHandlerFunction() === 'check') { ScriptApp.deleteTrigger(all[i]); }
  }
  ScriptApp.newTrigger('check').timeBased().everyMinutes(5).create();
  Logger.log('Timer created. Triggers now: ' + ScriptApp.getProjectTriggers().length);
}
