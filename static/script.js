const form = document.getElementById("prediction-form");
const resultBox = document.getElementById("prediction-result");

function toPayload(formElement) {
  const formData = new FormData(formElement);

  return {
    state: formData.get("state"),
    updated_on: formData.get("updated_on"),
    sessions: Number(formData.get("sessions") || 0),
    sites: Number(formData.get("sites") || 0),
    first_dose_administered: Number(formData.get("first_dose_administered") || 0),
    second_dose_administered: Number(formData.get("second_dose_administered") || 0),
    total_doses_administered: Number(formData.get("total_doses_administered") || 0),
    covaxin_doses_administered: Number(formData.get("covaxin_doses_administered") || 0),
    covishield_doses_administered: Number(formData.get("covishield_doses_administered") || 0),
    sputnik_v_doses_administered: Number(formData.get("sputnik_v_doses_administered") || 0),
    "18_44_years_doses_administered": Number(formData.get("18_44_years_doses_administered") || 0),
    "45_60_years_doses_administered": Number(formData.get("45_60_years_doses_administered") || 0),
    "60_years_doses_administered": Number(formData.get("60_years_doses_administered") || 0),
    total_vaccination: Number(formData.get("total_vaccination") || 0),
    vaccination_ratio: Number(formData.get("vaccination_ratio") || 0)
  };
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
