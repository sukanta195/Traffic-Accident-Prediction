import { useState } from "react";
import "./App.css";

const INITIAL_FORM_DATA = {
  driverAge: "25",
  driverExperience: "5",
  speedLimit: "100",
  numberOfVehicles: "1",
  alcoholConsumption: "Alcohol Consumed",
  weather: "Rainy",
  roadType: "Expressway",
  timeOfDay: "Afternoon",
  roadCondition: "Wet",
  vehicleType: "Truck",
  roadLightCondition: "Low Light",
  accidentSeverity: "Moderate",
};

const NUMERIC_FIELDS = [
  {
    name: "driverAge",
    label: "Driver Age",
    min: 16,
    max: 100,
    placeholder: "Driver Age",
  },
  {
    name: "driverExperience",
    label: "Driver Experience (years)",
    min: 0,
    max: 80,
    placeholder: "Driver Experience",
  },
  {
    name: "speedLimit",
    label: "Speed Limit (km/h)",
    min: 10,
    max: 200,
    placeholder: "Speed Limit",
  },
];

const DROPDOWN_FIELDS = [
  {
    name: "numberOfVehicles",
    label: "Number of Vehicles",
    options: ["1", "2", "3", "4", "5", "6+"],
  },
  {
    name: "alcoholConsumption",
    label: "Alcohol Consumption",
    options: ["No Alcohol", "Alcohol Consumed"],
  },
  {
    name: "weather",
    label: "Weather",
    options: ["Clear", "Rainy", "Foggy", "Snowy", "Windy", "Stormy"],
  },
  {
    name: "roadType",
    label: "Road Type",
    options: [
      "Expressway",
      "Highway",
      "City Road",
      "Rural Road",
      "Residential Street",
    ],
  },
  {
    name: "timeOfDay",
    label: "Time of Day",
    options: ["Morning", "Afternoon", "Evening", "Night"],
  },
  {
    name: "roadCondition",
    label: "Road Condition",
    options: [
      "Dry",
      "Wet",
      "Icy",
      "Slippery",
      "Damaged",
      "Under Construction",
    ],
  },
  {
    name: "vehicleType",
    label: "Vehicle Type",
    options: ["Car", "Motorcycle", "Truck", "Bus", "Van", "Bicycle"],
  },
  {
    name: "roadLightCondition",
    label: "Road Light Condition",
    options: [
      "Daylight",
      "Low Light",
      "Dark with Streetlights",
      "Dark without Streetlights",
    ],
  },
  {
    name: "accidentSeverity",
    label: "Accident Severity",
    options: ["Minor", "Moderate", "Severe", "Fatal"],
  },
];

function validateForm(values) {
  const errors = {};

  const age = Number(values.driverAge);
  const experience = Number(values.driverExperience);
  const speed = Number(values.speedLimit);

  if (values.driverAge === "" || Number.isNaN(age)) {
    errors.driverAge = "Driver Age is required.";
  } else if (age < 16 || age > 100) {
    errors.driverAge = "Driver Age must be between 16 and 100.";
  }

  if (values.driverExperience === "" || Number.isNaN(experience)) {
    errors.driverExperience = "Driver Experience is required.";
  } else if (experience < 0 || experience > 80) {
    errors.driverExperience = "Driver Experience must be between 0 and 80.";
  } else if (!errors.driverAge && experience > age) {
    errors.driverExperience = "Driver Experience cannot exceed Driver Age.";
  }

  if (values.speedLimit === "" || Number.isNaN(speed)) {
    errors.speedLimit = "Speed Limit is required.";
  } else if (speed < 10 || speed > 200) {
    errors.speedLimit = "Speed Limit must be between 10 and 200.";
  }

  for (const field of DROPDOWN_FIELDS) {
    if (!values[field.name] || String(values[field.name]).trim() === "") {
      errors[field.name] = `${field.label} is required.`;
    }
  }

  return errors;
}

const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:5000"
).replace(/\/+$/, "");
const API_URL = `${API_BASE_URL}/predict`;

function buildPayload(values) {
  return {
    Driver_Age: Number(values.driverAge),
    Driver_Experience: Number(values.driverExperience),
    Speed_Limit: Number(values.speedLimit),
    Number_of_Vehicles:
      values.numberOfVehicles === "6+" ? 6 : Number(values.numberOfVehicles),
    Driver_Alcohol: values.alcoholConsumption,
    Weather: values.weather,
    Road_Type: values.roadType,
    Time_of_Day: values.timeOfDay,
    Road_Condition: values.roadCondition,
    Vehicle_Type: values.vehicleType,
    Road_Light_Condition: values.roadLightCondition,
    Accident_Severity: values.accidentSeverity,
  };
}

function App() {
  const [formData, setFormData] = useState(INITIAL_FORM_DATA);
  const [errors, setErrors] = useState({});
  const [apiError, setApiError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);

  function handleChange(event) {
    const { name, value } = event.target;
    setFormData((prev) => ({
      ...prev,
      [name]: value,
    }));

    if (errors[name]) {
      setErrors((prev) => {
        const next = { ...prev };
        delete next[name];
        return next;
      });
    }

    if (apiError) {
      setApiError("");
    }

    if (predictionResult) {
      setPredictionResult(null);
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const validationErrors = validateForm(formData);

    if (Object.keys(validationErrors).length > 0) {
      setErrors(validationErrors);
      setApiError("");
      setPredictionResult(null);
      return;
    }

    setErrors({});
    setApiError("");
    setPredictionResult(null);
    setIsLoading(true);

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(buildPayload(formData)),
      });

      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }

      if (!response.ok) {
        if (data?.details && typeof data.details === "object") {
          const detailMessages = Object.values(data.details).join(" ");
          throw new Error(detailMessages || data.error || "Input validation failed.");
        }
        throw new Error(
          data?.error || `Prediction request failed (HTTP ${response.status}).`
        );
      }

      if (
        !data ||
        (data.prediction !== 0 && data.prediction !== 1) ||
        typeof data.probability !== "number"
      ) {
        throw new Error(
          "Received an unexpected response format from the prediction server."
        );
      }

      const probabilityPercent =
        typeof data.probability_percent === "number"
          ? data.probability_percent
          : Number((data.probability * 100).toFixed(2));

      setPredictionResult({
        prediction: data.prediction,
        label:
          data.label ||
          (data.prediction === 1 ? "Accident Likely" : "Accident Unlikely"),
        probabilityPercent,
        note: data.note || "",
      });
    } catch (error) {
      if (error instanceof TypeError) {
        setApiError(
          `Unable to connect to the prediction server at ${API_BASE_URL}. Make sure the backend is running (hosted free-tier servers may take up to 60 seconds to wake up).`
        );
      } else {
        setApiError(
          error.message || "Something went wrong while fetching the prediction."
        );
      }
    } finally {
      setIsLoading(false);
    }
  }

  const errorList = Object.values(errors);

  return (
    <div className="page-wrapper">
      <main className="container">
        <h1 className="page-title">
          <span className="title-icon" aria-hidden="true">
            🚦
          </span>
          <span>Traffic Accident Prediction</span>
        </h1>

        <section className="prediction-card" aria-label="Accident Prediction Form">
          <form className="prediction-form" onSubmit={handleSubmit} noValidate>
            <div className="input-grid">
              {NUMERIC_FIELDS.map((field) => (
                <div className="field-wrapper" key={field.name}>
                  <label className="sr-only" htmlFor={field.name}>
                    {field.label}
                  </label>
                  <input
                    id={field.name}
                    name={field.name}
                    type="number"
                    min={field.min}
                    max={field.max}
                    value={formData[field.name]}
                    onChange={handleChange}
                    placeholder={field.placeholder}
                    title={field.label}
                    aria-invalid={Boolean(errors[field.name])}
                    className={`form-control numeric-input${
                      errors[field.name] ? " has-error" : ""
                    }`}
                    required
                  />
                </div>
              ))}

              {DROPDOWN_FIELDS.map((field) => (
                <div className="field-wrapper" key={field.name}>
                  <label className="sr-only" htmlFor={field.name}>
                    {field.label}
                  </label>
                  <select
                    id={field.name}
                    name={field.name}
                    value={formData[field.name]}
                    onChange={handleChange}
                    title={field.label}
                    aria-invalid={Boolean(errors[field.name])}
                    className={`form-control select-input${
                      errors[field.name] ? " has-error" : ""
                    }`}
                    required
                  >
                    {field.options.map((option) => (
                      <option key={option} value={option}>
                        {option}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>

            <button
              type="submit"
              className="predict-button"
              disabled={isLoading}
            >
              {isLoading ? (
                <span className="button-loading">
                  <span className="spinner" aria-hidden="true" />
                  <span>Predicting...</span>
                </span>
              ) : (
                "Predict"
              )}
            </button>

            {errorList.length > 0 && (
              <div className="feedback-box error-box" role="alert">
                {errorList.join(" ")}
              </div>
            )}

            {apiError && (
              <div className="feedback-box error-box" role="alert">
                {apiError}
              </div>
            )}

            {predictionResult && (
              <div
                className={`result-box ${
                  predictionResult.prediction === 1
                    ? "result-likely"
                    : "result-unlikely"
                }`}
                role="status"
                aria-live="polite"
              >
                <div className="result-header">
                  <span className="result-label">{predictionResult.label}</span>
                  <span className="result-probability">
                    {predictionResult.probabilityPercent.toFixed(2)}% probability
                  </span>
                </div>
                <div className="result-bar-track" aria-hidden="true">
                  <div
                    className="result-bar-fill"
                    style={{
                      width: `${Math.min(
                        100,
                        Math.max(0, predictionResult.probabilityPercent)
                      )}%`,
                    }}
                  />
                </div>
                {predictionResult.note && (
                  <p className="result-note">{predictionResult.note}</p>
                )}
              </div>
            )}
          </form>
        </section>
      </main>
    </div>
  );
}

export default App;
