/* =========================================================
   ATTRISENSE AI - front-end interaction
   =========================================================

   This file holds ALL the JavaScript for the application:

     - the 4-step assessment wizard (navigation + validation)
     - the accordion panels on step 3
     - the review summary on step 4
     - submitting the profile to Flask as JSON
     - small helpers shared by the other pages

   The HTML stays structure only, CSS stays styling only.
   ========================================================= */

(function () {
    "use strict";

    /* -----------------------------------------------------
       SHARED HELPERS
       ----------------------------------------------------- */

    var printButton = document.getElementById("printButton");

    if (printButton) {
        printButton.addEventListener("click", function () {
            window.print();
        });
    }

    var form = document.getElementById("assessmentForm");

    // Every page loads this file, so stop here if the wizard is
    // not on the current page.
    if (!form) {
        return;
    }


    /* -----------------------------------------------------
       WIZARD STATE
       ----------------------------------------------------- */

    var TOTAL_STEPS = 4;

    var STEP_NAMES = {
        1: "Personal",
        2: "Career",
        3: "Work & Wellbeing",
        4: "Review"
    };

    // Numeric columns the model expects. Values for these are sent
    // as numbers, everything else is sent as text.
    var NUMERIC_FIELDS = [
        "Age",
        "DailyRate",
        "DistanceFromHome",
        "Education",
        "EnvironmentSatisfaction",
        "HourlyRate",
        "JobInvolvement",
        "JobLevel",
        "JobSatisfaction",
        "MonthlyIncome",
        "MonthlyRate",
        "NumCompaniesWorked",
        "PercentSalaryHike",
        "PerformanceRating",
        "RelationshipSatisfaction",
        "StockOptionLevel",
        "TotalWorkingYears",
        "TrainingTimesLastYear",
        "WorkLifeBalance",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "YearsWithCurrManager"
    ];

    // Groups used to build the review summary on step 4.
    var REVIEW_GROUPS = [
        {
            title: "👤 Personal profile",
            fields: [
                ["Age", "Age"],
                ["Gender", "Gender"],
                ["MaritalStatus", "Marital status"],
                ["Education", "Education level"],
                ["EducationField", "Education field"],
                ["DistanceFromHome", "Distance from home"]
            ]
        },
        {
            title: "💼 Career & tenure",
            fields: [
                ["Department", "Department"],
                ["JobRole", "Job role"],
                ["JobLevel", "Job level"],
                ["TotalWorkingYears", "Total working years"],
                ["YearsAtCompany", "Years at company"],
                ["YearsInCurrentRole", "Years in current role"],
                ["YearsSinceLastPromotion", "Years since last promotion"],
                ["YearsWithCurrManager", "Years with current manager"],
                ["NumCompaniesWorked", "Previous companies"]
            ]
        },
        {
            title: "🧠 Work & wellbeing",
            fields: [
                ["BusinessTravel", "Business travel"],
                ["OverTime", "Overtime"],
                ["JobInvolvement", "Job involvement"],
                ["WorkLifeBalance", "Work-life balance"],
                ["JobSatisfaction", "Job satisfaction"],
                ["EnvironmentSatisfaction", "Environment satisfaction"],
                ["RelationshipSatisfaction", "Relationship satisfaction"],
                ["TrainingTimesLastYear", "Training last year"]
            ]
        },
        {
            title: "💰 Compensation & performance",
            fields: [
                ["MonthlyIncome", "Monthly income"],
                ["DailyRate", "Daily rate"],
                ["HourlyRate", "Hourly rate"],
                ["MonthlyRate", "Monthly rate"],
                ["PercentSalaryHike", "Salary hike %"],
                ["StockOptionLevel", "Stock option level"],
                ["PerformanceRating", "Performance rating"]
            ]
        }
    ];

    // Values that read better in the review summary.
    var VALUE_LABELS = {
        "Non-Travel": "No travel",
        "Travel_Rarely": "Travels rarely",
        "Travel_Frequently": "Travels frequently"
    };

    var currentStep = 1;

    var progressFill = document.getElementById("progressFill");
    var progressLabel = document.getElementById("progressLabel");
    var progressPercent = document.getElementById("progressPercent");
    var reviewPanels = document.getElementById("reviewPanels");
    var errorBox = document.getElementById("formError");
    var errorText = document.getElementById("formErrorText");
    var submitButton = document.getElementById("submitButton");


    /* -----------------------------------------------------
       ERROR MESSAGES
       ----------------------------------------------------- */

    function showError(message) {
        if (!errorBox) {
            window.alert(message);
            return;
        }

        errorText.textContent = message;
        errorBox.classList.add("is-visible");
    }

    function clearError() {
        if (errorBox) {
            errorBox.classList.remove("is-visible");
        }
    }


    /* -----------------------------------------------------
       ACCORDION (step 3)
       ----------------------------------------------------- */

    var accordionHeaders = form.querySelectorAll(".accordion-header");

    Array.prototype.forEach.call(accordionHeaders, function (header) {
        header.addEventListener("click", function () {
            header.parentElement.classList.toggle("is-open");
        });
    });

    function openPanelContaining(element) {
        var panel = element.closest(".accordion-item");

        if (panel) {
            panel.classList.add("is-open");
        }
    }


    /* -----------------------------------------------------
       VALIDATION
       ----------------------------------------------------- */

    function validateStep(stepNumber) {
        var section = document.getElementById("step" + stepNumber);

        if (!section) {
            return true;
        }

        var controls = section.querySelectorAll("input, select");
        var seenRadioGroups = {};

        for (var i = 0; i < controls.length; i += 1) {
            var control = controls[i];

            // A radio group only needs checking once.
            if (control.type === "radio") {
                if (seenRadioGroups[control.name]) {
                    continue;
                }

                seenRadioGroups[control.name] = true;

                var checked = form.querySelector(
                    'input[name="' + control.name + '"]:checked'
                );

                if (!checked) {
                    openPanelContaining(control);
                    control.reportValidity();
                    control.scrollIntoView({
                        behavior: "smooth",
                        block: "center"
                    });
                    return false;
                }

                continue;
            }

            if (!control.checkValidity()) {
                openPanelContaining(control);
                control.reportValidity();
                control.scrollIntoView({
                    behavior: "smooth",
                    block: "center"
                });
                return false;
            }
        }

        return true;
    }


    /* -----------------------------------------------------
       STEP NAVIGATION
       ----------------------------------------------------- */

    function goToStep(target) {
        // Moving forward means every step in between must be valid.
        if (target > currentStep) {
            for (var step = currentStep; step < target; step += 1) {
                if (!validateStep(step)) {
                    return;
                }
            }
        }

        clearError();

        var sections = form.querySelectorAll(".form-step");

        Array.prototype.forEach.call(sections, function (section) {
            section.classList.toggle(
                "is-active",
                Number(section.dataset.step) === target
            );
        });

        var indicators = document.querySelectorAll("#stepIndicators .step");

        Array.prototype.forEach.call(indicators, function (indicator) {
            var number = Number(indicator.dataset.step);

            indicator.classList.remove("is-active", "is-done");

            if (number < target) {
                indicator.classList.add("is-done");
            } else if (number === target) {
                indicator.classList.add("is-active");
            }
        });

        var percent = Math.round((target / TOTAL_STEPS) * 100);

        progressFill.style.width = percent + "%";
        progressLabel.textContent =
            "Step " + target + " of " + TOTAL_STEPS + " · " + STEP_NAMES[target];
        progressPercent.textContent = percent + "% complete";

        if (target === TOTAL_STEPS) {
            buildReview();
        }

        currentStep = target;

        window.scrollTo({ top: 0, behavior: "smooth" });
    }

    var navButtons = form.querySelectorAll("[data-next]");

    Array.prototype.forEach.call(navButtons, function (button) {
        button.addEventListener("click", function () {
            goToStep(Number(button.dataset.next));
        });
    });


    /* -----------------------------------------------------
       REVIEW SUMMARY (step 4)
       ----------------------------------------------------- */

    function readValue(name) {
        var field = form.elements[name];

        if (!field) {
            return "";
        }

        // Radio groups come back as a collection.
        if (field instanceof RadioNodeList || field.length !== undefined
                && !field.tagName) {
            var checked = form.querySelector(
                'input[name="' + name + '"]:checked'
            );

            return checked ? checked.value : "";
        }

        return field.value;
    }

    function displayValue(name) {
        var value = readValue(name);

        if (value === "" || value === null) {
            return "—";
        }

        return VALUE_LABELS[value] || value;
    }

    function buildReview() {
        if (!reviewPanels) {
            return;
        }

        reviewPanels.innerHTML = "";

        REVIEW_GROUPS.forEach(function (group) {
            var block = document.createElement("div");
            block.className = "review-block";

            var heading = document.createElement("h3");
            heading.textContent = group.title;
            block.appendChild(heading);

            group.fields.forEach(function (pair) {
                var row = document.createElement("div");
                row.className = "review-row";

                var label = document.createElement("span");
                label.textContent = pair[1];

                var value = document.createElement("span");
                value.textContent = displayValue(pair[0]);

                row.appendChild(label);
                row.appendChild(value);
                block.appendChild(row);
            });

            reviewPanels.appendChild(block);
        });
    }


    /* -----------------------------------------------------
       "FILL WITH TRAINING AVERAGES" HELPER
       ----------------------------------------------------- */

    var fillButton = document.getElementById("fillSample");

    if (fillButton) {
        fillButton.addEventListener("click", function () {
            var sample = {};

            try {
                sample = JSON.parse(form.dataset.sample || "{}");
            } catch (error) {
                showError("Sample profile could not be loaded.");
                return;
            }

            Object.keys(sample).forEach(function (name) {
                var value = String(sample[name]);
                var field = form.elements[name];

                if (!field) {
                    return;
                }

                var radio = form.querySelector(
                    'input[name="' + name + '"][value="' + value + '"]'
                );

                if (radio) {
                    radio.checked = true;
                    return;
                }

                if (field.tagName) {
                    field.value = value;
                }
            });

            clearError();

            if (currentStep === TOTAL_STEPS) {
                buildReview();
            }
        });
    }


    /* -----------------------------------------------------
       SUBMIT TO FLASK
       ----------------------------------------------------- */

    function collectPayload() {
        var data = new FormData(form);
        var payload = {};

        data.forEach(function (value, key) {
            if (NUMERIC_FIELDS.indexOf(key) !== -1) {
                payload[key] = Number(value);
            } else {
                payload[key] = value;
            }
        });

        return payload;
    }

    form.addEventListener("submit", function (event) {
        event.preventDefault();

        clearError();

        // Validate every step before sending anything to the server.
        for (var step = 1; step <= TOTAL_STEPS; step += 1) {
            if (!validateStep(step)) {
                showError(
                    "Some required details are missing. Please complete " +
                    "the highlighted field."
                );
                return;
            }
        }

        var payload = collectPayload();

        submitButton.disabled = true;
        submitButton.textContent = "Analysing…";

        fetch(form.dataset.predictUrl || "/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        })
            .then(function (response) {
                return response.json().then(function (body) {
                    return { ok: response.ok, body: body };
                });
            })
            .then(function (result) {
                if (!result.ok || !result.body.ok) {
                    throw new Error(
                        result.body.error ||
                        "The prediction could not be completed."
                    );
                }

                window.location.href = result.body.result_url;
            })
            .catch(function (error) {
                submitButton.disabled = false;
                submitButton.textContent = "Analyse attrition risk";

                showError(
                    error.message ||
                    "Could not reach the prediction service. Please check " +
                    "that the Flask server is running and try again."
                );
            });
    });

}());
