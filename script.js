const form = document.getElementById('assessmentForm');

const API_URL = 'http://127.0.0.1:5000/api/predict';

function getHistory() {
  return JSON.parse(
    localStorage.getItem('mentalHealthHistory') || '[]'
  );
}

function saveAssessment(a) {
  localStorage.setItem('mentalHealthLatest', JSON.stringify(a));

  const history = getHistory();
  history.unshift(a);

  localStorage.setItem(
    'mentalHealthHistory',
    JSON.stringify(history.slice(0, 10))
  );
}

// Submit assessment to the Flask machine-learning backend
if (form) {
  form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const submitButton = form.querySelector(
      'button[type="submit"], input[type="submit"]'
    );

    if (submitButton) {
      submitButton.disabled = true;
      if (submitButton.tagName === 'BUTTON') {
        submitButton.textContent = 'Predicting...';
      } else {
        submitButton.value = 'Predicting...';
      }
    }

    try {
      const data = new FormData(form);

      const answers = {
        age: Number(data.get('age')),
        academic: Number(data.get('academic')),
        study: Number(data.get('study')),
        sleep: Number(data.get('sleep')),
        activity: Number(data.get('activity')),
        social: Number(data.get('social')),
        stress: Number(data.get('stress')),
        satisfaction: Number(data.get('satisfaction')),
        mood: Number(data.get('mood'))
      };

      // Send answers to the Flask API
      const response = await fetch(API_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(answers)
      });

      const result = await response.json();

      if (!response.ok) {
        throw new Error(result.error || 'Prediction failed.');
      }

      // These are questionnaire input indicators,
      // not explanations of the ML model.
      const labels = [
        ['Stress level', answers.stress],
        ['Sleep quality', answers.sleep],
        ['Mood', answers.mood],
        ['Academic pressure', answers.academic],
        ['Social interaction', answers.social],
        ['Physical activity', answers.activity],
        ['Study/work satisfaction', answers.satisfaction]
      ];

      const factors = labels
        .filter(item => item[1] > 0)
        .map(item => [
          item[0],
          Math.round((item[1] / 2) * 100)
        ])
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4);

      if (factors.length === 0) {
        factors.push(['Balanced questionnaire responses', 0]);
      }

      // Save the model's prediction and assessment history
      const assessment = {
        answers: answers,
        score: result.score,
        category: result.category,
        date: new Date().toLocaleDateString(),
        factors: factors,
        notice: result.notice,
        modelType: result.model_type
      };

      saveAssessment(assessment);

      // Open the result page
      window.location.href = 'result.html';

    } catch (error) {
      console.error('Prediction error:', error);

      alert(
        'Unable to get a prediction. Make sure your Flask backend ' +
        'is running at http://127.0.0.1:5000 and try again.\n\n' +
        error.message
      );

    } finally {
      if (submitButton) {
        submitButton.disabled = false;

        if (submitButton.tagName === 'BUTTON') {
          submitButton.textContent = 'Submit Assessment';
        } else {
          submitButton.value = 'Submit Assessment';
        }
      }
    }
  });
}

// Display the prediction on result.html
if (location.pathname.endsWith('result.html')) {
  const assessment = JSON.parse(
    localStorage.getItem('mentalHealthLatest') || 'null'
  );

  if (assessment) {
    document.getElementById('score').textContent =
      assessment.score;

    document.getElementById('category').textContent =
      assessment.category;

    document.getElementById('factorList').innerHTML =
      assessment.factors.map(factor => `
        <div class="factor">
          <div class="factor-head">
            <span>${factor[0]}</span>
            <b>${Math.min(100, factor[1])}%</b>
          </div>
          <div class="bar">
            <div style="width:${Math.min(100, factor[1])}%"></div>
          </div>
        </div>
      `).join('');
  }
}

// Display saved assessments on dashboard.html
if (location.pathname.endsWith('dashboard.html')) {
  const history = getHistory();
  const latest = history[0];

  document.getElementById('count').textContent =
    history.length;

  if (latest) {
    document.getElementById('latestScore').textContent =
      latest.score;

    document.getElementById('latestCategory').textContent =
      latest.category;
  }

  document.getElementById('history').innerHTML =
    history.length
      ? history.map(assessment => `
          <div class="history-row">
            <span>${assessment.date}</span>
            <strong>${assessment.score}/100</strong>
            <span>${assessment.category}</span>
          </div>
        `).join('')
      : '<p class="note">No predictions yet. Start an assessment.</p>';
}