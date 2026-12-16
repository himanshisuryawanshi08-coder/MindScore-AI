

const doList = document.getElementById("doList");
const avoidList = document.getElementById("avoidList");

const assessment = JSON.parse(
  localStorage.getItem("mentalHealthLatest") || "null"
);

const doTips = [];
const avoidTips = [];

// Display recommendations
if (!assessment || !assessment.answers) {
  doList.textContent =
    "Please complete a new assessment to get personalized suggestions.";

  avoidList.textContent =
    "Your recommendations will appear after an assessment.";
} else {
  const answers = assessment.answers;

  if (answers.stress === 2) {
    doTips.push("Take regular breaks and try relaxing breathing exercises.");
    avoidTips.push("Avoid overworking without taking breaks.");
  }

  if (answers.sleep === 2) {
    doTips.push("Maintain a consistent sleep schedule.");
    avoidTips.push("Avoid excessive screen time before bedtime.");
  }

  if (answers.activity === 2) {
    doTips.push("Try walking or doing light physical activity regularly.");
    avoidTips.push("Avoid sitting continuously for long periods.");
  }

  if (answers.mood === 2) {
    doTips.push("Talk with someone you trust and make time for enjoyable activities.");
    avoidTips.push("Avoid isolating yourself when you need support.");
  }

  if (answers.social === 2) {
    doTips.push("Stay connected with supportive friends or family.");
    avoidTips.push("Avoid withdrawing from social connections completely.");
  }

  if (answers.academic === 2) {
    doTips.push("Divide study or work tasks into smaller manageable goals.");
    avoidTips.push("Avoid unrealistic study schedules.");
  }

  if (answers.satisfaction === 2) {
    doTips.push("Set achievable goals and recognize your progress.");
    avoidTips.push("Avoid constantly comparing your progress with others.");
  }

  if (doTips.length === 0) {
    doTips.push("Continue maintaining healthy sleep, activity and social habits.");
    avoidTips.push("Avoid neglecting rest and regular self-care.");
  }

  function displayTips(element, tips) {
    const list = document.createElement("ul");
    list.style.paddingLeft = "22px";

    tips.forEach((tip) => {
      const item = document.createElement("li");
      item.textContent = tip;
      item.style.marginBottom = "14px";
      list.appendChild(item);
    });

    element.replaceChildren(list);
  }

  displayTips(doList, doTips);
  displayTips(avoidList, avoidTips);
}


// =====================================
// WELLNESS FACTORS GRAPH
// =====================================

const chartCanvas = document.getElementById("recommendationChart");

if (chartCanvas && assessment && assessment.answers) {

  const answers = assessment.answers;

  const labels = [
    "Academic",
    "Study",
    "Sleep",
    "Activity",
    "Social",
    "Stress",
    "Satisfaction",
    "Mood"
  ];

  const values = [
    answers.academic,
    answers.study,
    answers.sleep,
    answers.activity,
    answers.social,
    answers.stress,
    answers.satisfaction,
    answers.mood
  ];

  // Check that all graph values are available
  const validValues = values.every(
    value => value !== undefined && value !== null && !isNaN(Number(value))
  );

  if (validValues) {

    new Chart(chartCanvas, {
      type: "bar",

      data: {
        labels: labels,

        datasets: [{
          label: "Questionnaire Response Level (0–2)",

          data: values.map(Number),

          backgroundColor: [
            "#6C63FF",
            "#36A2EB",
            "#4BC0C0",
            "#7BC96F",
            "#FFCD56",
            "#FF6384",
            "#9966FF",
            "#FF9F40"
          ],

          borderRadius: 7,
          borderWidth: 0
        }]
      },

      options: {
        responsive: true,
        maintainAspectRatio: false,

        scales: {
          y: {
            beginAtZero: true,
            min: 0,
            max: 2,

            ticks: {
              stepSize: 1
            },

            title: {
              display: true,
              text: "Response Level"
            }
          },

          x: {
            ticks: {
              autoSkip: false
            }
          }
        },

        plugins: {
          legend: {
            display: true
          },

          tooltip: {
            callbacks: {
              label: function(context) {
                return "Response Level: " + context.raw;
              }
            }
          }
        }
      }
    });

  } else {
    chartCanvas.parentElement.innerHTML =
      "<p>Graph data is unavailable. Please complete a new assessment.</p>";
  }

} else if (chartCanvas) {

  chartCanvas.parentElement.innerHTML =
    "<p>Please complete an assessment to view your wellness factors graph.</p>";

}
