const input = document.getElementById("videoInput");
const chooseButton = document.getElementById("chooseButton");
const analyzeButton = document.getElementById("analyzeButton");
const dropZone = document.getElementById("dropZone");
const fileName = document.getElementById("fileName");
const status = document.getElementById("status");
const result = document.getElementById("result");

let selectedFile = null;

chooseButton.addEventListener("click", () => input.click());
input.addEventListener("change", () => setFile(input.files[0]));

dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
    setFile(event.dataTransfer.files[0]);
});

function setFile(file) {
    if (!file) return;
    if (!file.type.startsWith("video/")) {
        status.textContent = "Please select a video file.";
        return;
    }

    selectedFile = file;
    fileName.textContent = file.name;
    analyzeButton.disabled = false;
    result.classList.add("hidden");
    status.textContent = "Ready to analyze.";
}

analyzeButton.addEventListener("click", async () => {
    if (!selectedFile) return;

    analyzeButton.disabled = true;
    status.textContent = "Analyzing video and audio...";
    result.classList.add("hidden");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed.");
        }

        renderResult(data);
        status.textContent = "Analysis complete.";
    } catch (error) {
        status.textContent = error.message;
    } finally {
        analyzeButton.disabled = false;
    }
});

function renderResult(data) {
    result.classList.remove("hidden");

    document.getElementById("prediction").textContent = data.prediction;
    document.getElementById("confidenceValue").textContent =
        `${data.confidence_percent.toFixed(1)}%`;
    document.getElementById("confidenceBar").style.width =
        `${data.confidence_percent}%`;
    document.getElementById("confidenceLevel").textContent =
        data.confidence_level;
    document.getElementById("entropy").textContent =
        data.entropy.toFixed(3);
    document.getElementById("framesUsed").textContent =
        data.frames_used;
    document.getElementById("confidenceBadge").textContent =
        data.confidence_level;

    const container = document.getElementById("probabilities");
    container.innerHTML = "";

    for (const [label, probability] of Object.entries(data.probabilities)) {
        const percent = probability * 100;

        const row = document.createElement("div");
        row.className = "prob-row";
        row.innerHTML = `
            <div class="prob-label">
                <span>${label}</span>
                <strong>${percent.toFixed(1)}%</strong>
            </div>
            <div class="prob-track">
                <div class="prob-fill" style="width: ${percent}%"></div>
            </div>
        `;

        container.appendChild(row);
    }
}
