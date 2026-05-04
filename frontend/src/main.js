const API_URL = 'http://localhost:8000';
let chartInstance = null;

const chatHistory = document.getElementById('chat-history');
const chatForm = document.getElementById('chat-form');
const queryInput = document.getElementById('query-input');
const sendBtn = document.getElementById('send-btn');
const refreshStatsBtn = document.getElementById('refresh-stats');
const epsilonDisplay = document.getElementById('epsilon-display');

const stepClassify = document.getElementById('step-classify');
const stepRoute = document.getElementById('step-route');
const stepEvaluate = document.getElementById('step-evaluate');

document.addEventListener('DOMContentLoaded', () => {
  initChart();
  fetchStats();
});

chatForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;

  addMessage(query, 'user-msg', '👤');
  queryInput.value = '';
  
  toggleInput(false);
  const typingIndicatorId = showTypingIndicator();
  resetSteps();

  try {
    const response = await fetch(`${API_URL}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: query, thread_id: 'ui_session' })
    });
    
    const data = await response.json();
    removeElement(typingIndicatorId);
    
    if (data.error) {
      addMessage(`Error: ${data.error}`, 'system-msg', '⚠️');
      toggleInput(true);
      return;
    }

    await animateProcess(data);
    addMessage(data.answer, 'system-msg', '🤖');
    fetchStats();
    epsilonDisplay.textContent = `ε: ${(data.epsilon ?? 0).toFixed(3)}`;

  } catch (err) {
    removeElement(typingIndicatorId);
    addMessage(`Connection error. Is the FastAPI backend running on port 8000?`, 'system-msg', '⚠️');
    console.error(err);
  } finally {
    toggleInput(true);
  }
});

function addMessage(text, className, avatarChar) {
  const msgDiv = document.createElement('div');
  msgDiv.className = `message ${className}`;
  
  let formattedText = text
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\n\n/g, '</p><p>')
    .replace(/\n/g, '<br>');
  formattedText = `<p>${formattedText}</p>`;
    
  msgDiv.innerHTML = `
    <div class="msg-avatar">${avatarChar}</div>
    <div class="msg-content">${formattedText}</div>
  `;
  chatHistory.appendChild(msgDiv);
  chatHistory.scrollTop = chatHistory.scrollHeight;
}

function showTypingIndicator() {
  const id = 'typing-' + Date.now();
  const msgDiv = document.createElement('div');
  msgDiv.id = id;
  msgDiv.className = `message system-msg`;
  msgDiv.innerHTML = `
    <div class="msg-avatar">🤖</div>
    <div class="msg-content" style="padding: 12px 16px;">
      <div class="typing-indicator">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    </div>
  `;
  chatHistory.appendChild(msgDiv);
  chatHistory.scrollTop = chatHistory.scrollHeight;
  return id;
}

function removeElement(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

function toggleInput(enabled) {
  queryInput.disabled = !enabled;
  sendBtn.disabled = !enabled;
  if (enabled) queryInput.focus();
}

function resetSteps() {
  document.querySelectorAll('.step').forEach(el => el.classList.remove('active'));
  stepClassify.querySelector('.step-desc').innerHTML = 'Awaiting query...';
  stepRoute.querySelector('.step-desc').innerHTML = 'Selecting strategy...';
  stepEvaluate.querySelector('.step-desc').innerHTML = 'LLM-as-a-Judge scoring...';
}

async function animateProcess(data) {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  
  stepClassify.classList.add('active');
  stepClassify.querySelector('.step-desc').innerHTML = `Detected Type: <span class="highlight-type">${data.query_type}</span>`;
  await sleep(600);
  
  stepRoute.classList.add('active');
  stepRoute.querySelector('.step-desc').innerHTML = `Epsilon-Greedy chose: <span class="highlight-strategy">${data.chosen_strategy}</span>`;
  await sleep(600);
  
  stepEvaluate.classList.add('active');
  const evalScore = data.eval_score ?? 0;
  const scoreClass = evalScore > 0.7 ? 'highlight-high-score' : 'highlight-score';
  stepEvaluate.querySelector('.step-desc').innerHTML = `Judge Score: <span class="${scoreClass}">${evalScore.toFixed(2)}</span><br><small style="color:#94a3b8">"${data.eval_rubric || 'N/A'}"</small>`;
  await sleep(400);
}

refreshStatsBtn.addEventListener('click', fetchStats);

async function fetchStats() {
  try {
    const res = await fetch(`${API_URL}/stats`);
    const data = await res.json();
    if(data.q_table) {
      updateChart(data.q_table);
    }
    if(data.epsilon !== undefined) {
      epsilonDisplay.textContent = `ε: ${(data.epsilon ?? 0).toFixed(3)}`;
    }
  } catch(e) {
    console.error("Failed to fetch stats", e);
  }
}

function initChart() {
  const ctx = document.getElementById('qTableChart').getContext('2d');
  
  chartInstance = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['factual', 'analytical', 'creative', 'comparison'],
      datasets: []
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: 'top',
          labels: { color: '#e2e8f0', usePointStyle: true, boxWidth: 8 }
        },
        tooltip: {
          mode: 'index',
          intersect: false,
          backgroundColor: 'rgba(15, 17, 21, 0.9)',
          titleColor: '#fff',
          bodyColor: '#e2e8f0',
          borderColor: 'rgba(255,255,255,0.1)',
          borderWidth: 1
        }
      },
      scales: {
        x: {
          grid: { color: 'rgba(255,255,255,0.05)' },
          ticks: { color: '#94a3b8' }
        },
        y: {
          beginAtZero: true,
          max: 1.0,
          grid: { color: 'rgba(255,255,255,0.05)' },
          ticks: { color: '#94a3b8' }
        }
      },
      animation: {
        duration: 800,
        easing: 'easeOutQuart'
      }
    }
  });
}

function updateChart(qTable) {
  if (!chartInstance) return;
  
  const queryTypes = Object.keys(qTable);
  const strategies = Object.keys(qTable[queryTypes[0]]);
  
  const colors = {
    'dense': '#3b82f6',
    'sparse': '#10b981',
    'hyde': '#8b5cf6',
    'step-back': '#f59e0b',
    'hybrid': '#ec4899'
  };
  
  const datasets = strategies.map(strategy => {
    return {
      label: strategy,
      data: queryTypes.map(qt => qTable[qt][strategy] || 0),
      backgroundColor: colors[strategy] || '#fff',
      borderRadius: 4,
      barPercentage: 0.8,
      categoryPercentage: 0.9
    };
  });
  
  chartInstance.data.labels = queryTypes;
  chartInstance.data.datasets = datasets;
  chartInstance.update();
}
