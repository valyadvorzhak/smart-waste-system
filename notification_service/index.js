// Notification service: forwards alerts from MQTT to Telegram (if configured) and to the log.
const mqtt = require('mqtt');
const https = require('https');

const BROKER = process.env.MQTT_URL || 'mqtt://waste-mqtt-broker:1883';
const TOPIC = 'waste/alerts';
const TELEGRAM_TOKEN = process.env.TELEGRAM_TOKEN || '';   // never commit the token
const CHAT_ID = process.env.TELEGRAM_CHAT_ID || '';

function sendTelegram(text) {
  if (!TELEGRAM_TOKEN || !CHAT_ID) return;
  const url = `https://api.telegram.org/bot${TELEGRAM_TOKEN}/sendMessage?chat_id=${CHAT_ID}&text=${encodeURIComponent(text)}`;
  https.get(url, (res) => console.log(res.statusCode === 200 ? '📱 доставлено в Telegram' : `📱 помилка Telegram ${res.statusCode}`))
       .on('error', (e) => console.error('📱 помилка мережі', e.message));
}

const client = mqtt.connect(BROKER);
client.on('connect', () => { console.log('✅ Сповіщення підключено до MQTT'); client.subscribe(TOPIC); });
client.on('message', (topic, message) => {
  let a;
  try { a = JSON.parse(message.toString()); } catch (e) { return; }
  const text = `🚨 ${a.message}\n📍 Майданчик: ${a.site_id ?? a.bin_id ?? '—'}\n⏰ ${new Date().toLocaleString('uk-UA')}`;
  console.log(text);
  sendTelegram(text);
});
