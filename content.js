// ==============================
// PHISHING CHECKER — LOGISTIC REGRESSION (TUNED)
// ==============================

// ==============================
// MODEL WEIGHTS (tuned, C=0.001, scaled)
// ==============================
const MODEL_WEIGHTS = {
    having_IPhaving_IP_Address: 0.13052134134047777,
    URLURL_Length:             -0.01292703261404466,
    Shortining_Service:        -0.07601809428611442,
    having_At_Symbol:           0.06554849091463393,
    double_slash_redirecting:   0.0029685078708542568,
    Prefix_Suffix:              0.315959864460295,
    having_Sub_Domain:          0.2369727257066211,
    SSLfinal_State:             0.7068829907308529,
    HTTPS_token:               -0.04185037323997494,
};

const BIAS = 0.3282415365542487;

// ==============================
// SCALER VALUES (from scaler.json)
// ==============================
const SCALER = {
    having_IPhaving_IP_Address: { mean: 0.3143374038896427,  scale: 0.9493113274979498 },
    URLURL_Length:              { mean: -0.6304839439167798, scale: 0.7682957292182849 },
    Shortining_Service:         { mean: 0.7381275440976933,  scale: 0.6746611954487287 },
    having_At_Symbol:           { mean: 0.6992311171415649,  scale: 0.7148956880699164 },
    double_slash_redirecting:   { mean: 0.7435549525101763,  scale: 0.6686748332318103 },
    Prefix_Suffix:              { mean: -0.7315694255992763, scale: 0.6817669510385092 },
    having_Sub_Domain:          { mean: 0.06524197195838986, scale: 0.8178356798596348 },
    SSLfinal_State:             { mean: 0.24412030755314337, scale: 0.9129913320067166 },
    HTTPS_token:                { mean: 0.6766169154228856,  scale: 0.7363352156209967 },
};

// ==============================
// FEATURE EXTRACTION
// ==============================
function extractFeatures(url) {
    let features = {};

    try {
        const parsed = new URL(url);
        const hostname = parsed.hostname.toLowerCase();

        // 1. IP address as hostname
        features.having_IPhaving_IP_Address =
            /^\d+\.\d+\.\d+\.\d+$/.test(hostname) ? -1 : 1;

        // 2. URL length
        if (url.length < 54)       features.URLURL_Length = 1;
        else if (url.length <= 75) features.URLURL_Length = 0;
        else                       features.URLURL_Length = -1;

        // 3. URL shortener
        features.Shortining_Service =
            /bit\.ly|tinyurl|t\.co|goo\.gl|ow\.ly|is\.gd|rb\.gy/i.test(hostname) ? -1 : 1;

        // 4. @ symbol
        features.having_At_Symbol =
            url.includes("@") ? -1 : 1;

        // 5. Double slash redirect
        const afterProtocol = url.indexOf("//", 7);
        features.double_slash_redirecting =
            afterProtocol > 7 ? -1 : 1;

        // 6. Hyphen in domain
        features.Prefix_Suffix =
            hostname.includes("-") ? -1 : 1;

        // 7. Subdomains
        const parts = hostname.split(".");
        if (parts.length <= 3)      features.having_Sub_Domain = 1;
        else if (parts.length == 4) features.having_Sub_Domain = 0;
        else                        features.having_Sub_Domain = -1;

        // 8. HTTPS
        features.SSLfinal_State =
            parsed.protocol === "https:" ? 1 : -1;

        // 9. "https" word inside domain name
        features.HTTPS_token =
            hostname.includes("https") ? -1 : 1;

    } catch (err) {
        Object.keys(MODEL_WEIGHTS).forEach(k => features[k] = -1);
    }

    return features;
}

// ==============================
// SCALE FEATURES
// ==============================
function scaleFeatures(features) {
    let scaled = {};
    for (const [key, value] of Object.entries(features)) {
        if (SCALER[key] !== undefined) {
            scaled[key] = (value - SCALER[key].mean) / SCALER[key].scale;
        }
    }
    return scaled;
}

// ==============================
// SIGMOID
// ==============================
function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

// ==============================
// PREDICT
// ==============================
function predict(url) {
    const features = extractFeatures(url);
    const scaled = scaleFeatures(features);

    let rawScore = BIAS;
    for (const [feature, weight] of Object.entries(MODEL_WEIGHTS)) {
        if (scaled[feature] !== undefined) {
            rawScore += weight * scaled[feature];
        }
    }

    const probability = sigmoid(rawScore);
    return { probability, features };
}

// ==============================
// TOOLTIP
// ==============================
let tooltip = document.createElement("div");

tooltip.style.position = "fixed";
tooltip.style.color = "white";
tooltip.style.padding = "6px 10px";
tooltip.style.borderRadius = "5px";
tooltip.style.fontSize = "12px";
tooltip.style.display = "none";
tooltip.style.zIndex = "10000";

document.body.appendChild(tooltip);

// ==============================
// MAIN LOGIC
// ==============================
document.addEventListener("mouseover", function(e) {

    let link = e.target.closest("a");

    if (link && link.href) {

        try {
            let url = link.href;
            let result = predict(url);

            let isPhishing = result.probability < 0.5;

            console.log("URL:", url);
            console.log("Safe probability:", result.probability.toFixed(4));
            console.log("Verdict:", isPhishing ? "PHISHING" : "SAFE");

            let text = isPhishing ? "⚠️ Phishing Link" : "✅ Safe Link";
            let color = isPhishing ? "red" : "green";

            tooltip.innerText = text;
            tooltip.style.background = color;
            tooltip.style.display = "block";

            tooltip.style.top = (e.pageY + 10) + "px";
            tooltip.style.left = (e.pageX + 10) + "px";

        } catch (err) {
            console.error("Error:", err);
        }
    }
});

// ==============================
// HIDE TOOLTIP
// ==============================
document.addEventListener("mouseout", function(e) {
    let link = e.target.closest("a");
    if (link) {
        tooltip.style.display = "none";
    }
});