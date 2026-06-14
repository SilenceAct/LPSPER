function results = demo_LPSPER_Salinas(dataDirectory, parameterSet)
%DEMO_LPSPER_SALINAS Run the Salinas LPSPER classification experiment.
%   RESULT = DEMO_LPSPER_SALINAS uses the parameters from the supplied
%   reference code. Set PARAMETERSET to "paper" to use the values reported
%   in Section IV-B of the article.

rootDirectory = fileparts(mfilename("fullpath"));
if nargin < 1 || strlength(string(dataDirectory)) == 0
    dataDirectory = fullfile(rootDirectory, "data");
end
if nargin < 2
    parameterSet = "reference";
end
addpath(fullfile(rootDirectory, "src"));

cubeFile = fullfile(dataDirectory, "Salinas_corrected.mat");
labelFile = fullfile(dataDirectory, "Salinas_gt.mat");
if ~isfile(cubeFile) || ~isfile(labelFile)
    error("LPSPER:MissingDataset", ...
        "Place Salinas_corrected.mat and Salinas_gt.mat in %s.", ...
        dataDirectory);
end

cubeData = load(cubeFile);
labelData = load(labelFile);
cube = get_named_variable(cubeData, "salinas_corrected");
groundTruth = get_named_variable(labelData, "salinas_gt");

filteredCube = average_filter_cube(double(cube), 5);
[X, labels, linearIndex] = extract_labeled_pixels(filteredCube, groundTruth);
[X, normalization] = reference_normalize(X); %#ok<ASGLU>

switch lower(string(parameterSet))
    case "reference"
        lambda1 = 1e-4;
        lambda2 = 1e-4;
        lambda3 = 1e-1;
    case "paper"
        lambda1 = 5e-3;
        lambda2 = 5e-4;
        lambda3 = 5e-2;
    otherwise
        error("LPSPER:InvalidParameterSet", ...
            "parameterSet must be ""reference"" or ""paper"".");
end

numTrials = 10;
trainingRatio = 0.01;
numDimensions = 30;
trialMetrics = struct([]);
bestOverallAccuracy = -inf;
bestClassification = [];
bestObjective = [];

fprintf("LPSPER on Salinas (%s parameters)\n", parameterSet);
for trial = 1:numTrials
    [trainIndex, testIndex] = stratified_split(labels, trainingRatio, trial);
    options = struct( ...
        "NumDimensions", numDimensions, ...
        "Lambda1", lambda1, ...
        "Lambda2", lambda2, ...
        "Lambda3", lambda3, ...
        "MaxIterations", 10, ...
        "Tolerance", 1e-5);
    model = lpsper(X(trainIndex, :), labels(trainIndex), options);
    trainEmbedding = transform_lpsper(model, X(trainIndex, :));
    testEmbedding = transform_lpsper(model, X(testIndex, :));
    prediction = one_nn_predict( ...
        trainEmbedding, labels(trainIndex), testEmbedding, true);
    metrics = classification_metrics(labels(testIndex), prediction);
    if trial == 1
        trialMetrics = repmat(metrics, numTrials, 1);
    else
        trialMetrics(trial) = metrics;
    end

    fprintf("  trial %2d: OA %.2f%%, AA %.2f%%, kappa %.2f%%\n", ...
        trial, 100 * metrics.OverallAccuracy, ...
        100 * metrics.AverageAccuracy, 100 * metrics.Kappa);

    if metrics.OverallAccuracy > bestOverallAccuracy
        bestOverallAccuracy = metrics.OverallAccuracy;
        classification = zeros(size(labels));
        classification(trainIndex) = labels(trainIndex);
        classification(testIndex) = prediction;
        bestClassification = classification;
        bestObjective = model.Objective;
    end
end

overall = [trialMetrics.OverallAccuracy]';
average = [trialMetrics.AverageAccuracy]';
kappa = [trialMetrics.Kappa]';
perClass = cat(2, trialMetrics.PerClassAccuracy);
results = struct();
results.ParameterSet = parameterSet;
results.Settings = struct( ...
    "TrainingRatio", trainingRatio, ...
    "NumTrials", numTrials, ...
    "NumDimensions", numDimensions, ...
    "Lambda1", lambda1, ...
    "Lambda2", lambda2, ...
    "Lambda3", lambda3);
results.OverallAccuracy = [mean(overall), std(overall)];
results.AverageAccuracy = [mean(average), std(average)];
results.Kappa = [mean(kappa), std(kappa)];
results.PerClassAccuracy = [mean(perClass, 2), std(perClass, 0, 2)];
results.Trials = trialMetrics;

fprintf("Mean +/- std: OA %.2f +/- %.2f%%, AA %.2f +/- %.2f%%, " + ...
    "kappa %.2f +/- %.2f%%\n", ...
    100 * results.OverallAccuracy(1), 100 * results.OverallAccuracy(2), ...
    100 * results.AverageAccuracy(1), 100 * results.AverageAccuracy(2), ...
    100 * results.Kappa(1), 100 * results.Kappa(2));

classificationMap = zeros(size(groundTruth));
classificationMap(linearIndex) = bestClassification;
figure("Name", "LPSPER Salinas results");
subplot(1, 2, 1);
imagesc(classificationMap);
axis image off;
title(sprintf("Best classification map (OA %.2f%%)", ...
    100 * bestOverallAccuracy));
subplot(1, 2, 2);
plot(1:numel(bestObjective), bestObjective, "b-o", "LineWidth", 1.2);
xlabel("Outer iteration");
ylabel("Objective value");
title("LPSPER convergence");
grid on;
end

function value = get_named_variable(data, expectedName)
if isfield(data, expectedName)
    value = data.(expectedName);
    return;
end
names = fieldnames(data);
if numel(names) ~= 1
    error("LPSPER:UnexpectedDatasetVariable", ...
        "Expected variable %s in the MAT file.", expectedName);
end
value = data.(names{1});
end
