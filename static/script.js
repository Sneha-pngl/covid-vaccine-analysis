const form = document.getElementById("prediction-form");
const resultBox = document.getElementById("prediction-result");

function toPayload(formElement) {
  const formData = new FormData(formElement);
  const payload = {};

  for (const [key, value] of formData.entries()) {
    if (value === "") {
      continue;
    }

    if (key === "state" || key === "updated_on") {
      payload[key] = value;
      continue;
    }

    payload[key] = Number(value);
  }

  return payload;
}

async function submitPrediction(event) {
  event.preventDefault();
  const payload = toPayload(form);

  resultBox.innerHTML = "<p>Running prediction...</p>";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction request failed.");
    }

    resultBox.innerHTML = `
      <p>Best model used</p>
      <div class="result-number">${data.predicted_total_vaccinations.toLocaleString()}</div>
      <p><strong>${data.best_model}</strong></p>
      <p>Prediction based on the feature values submitted from the form.</p>
    `;
  } catch (error) {
    resultBox.innerHTML = `<p>${error.message}</p>`;
  }
}

if (form) {
  form.addEventListener("submit", submitPrediction);
}
