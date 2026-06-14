function run_tests
%RUN_TESTS Run lightweight LPSPER regression tests.

rootDirectory = fileparts(fileparts(mfilename("fullpath")));
addpath(fullfile(rootDirectory, "src"));

rng(3, "twister");
samplesPerClass = 12;
labels = repelem((1:3)', samplesPerClass);
centers = [2 0 0 0 0; 0 2 0 0 0; 0 0 2 0 0];
X = zeros(numel(labels), 5);
for classId = 1:3
    index = labels == classId;
    X(index, :) = centers(classId, :) + 0.1 * randn(samplesPerClass, 5);
end

[trainIndex, testIndex] = stratified_split(labels, 0.5, 9);
[trainAgain, testAgain] = stratified_split(labels, 0.5, 9);
assert(isequal(trainIndex, trainAgain));
assert(isequal(testIndex, testAgain));

options = struct( ...
    "NumDimensions", 3, ...
    "Lambda1", 1e-3, ...
    "Lambda2", 1e-2, ...
    "Lambda3", 1e-2, ...
    "MaxIterations", 3, ...
    "ADMM", struct("MaxIterations", 15));
model = lpsper(X(trainIndex, :), labels(trainIndex), options);
assert(isequal(size(model.Projection), [5, 3]));
assert(all(isfinite(model.Projection), "all"));
assert(all(isfinite(model.Objective)));

trainEmbedding = transform_lpsper(model, X(trainIndex, :));
testEmbedding = transform_lpsper(model, X(testIndex, :));
prediction = one_nn_predict(trainEmbedding, labels(trainIndex), testEmbedding);
metrics = classification_metrics(labels(testIndex), prediction);
assert(metrics.OverallAccuracy > 0.80);

perfect = classification_metrics(labels, labels);
assert(abs(perfect.OverallAccuracy - 1) < eps);
assert(abs(perfect.AverageAccuracy - 1) < eps);
assert(abs(perfect.Kappa - 1) < eps);
fprintf("All LPSPER tests passed.\n");
end
