function metrics = classification_metrics(trueLabels, predictedLabels)
%CLASSIFICATION_METRICS Compute per-class accuracy, AA, OA, and kappa.

trueLabels = trueLabels(:);
predictedLabels = predictedLabels(:);
classes = unique([trueLabels; predictedLabels]);
[~, trueIndex] = ismember(trueLabels, classes);
[~, predictedIndex] = ismember(predictedLabels, classes);
confusion = accumarray([trueIndex, predictedIndex], 1, ...
    [numel(classes), numel(classes)]);

perClass = diag(confusion) ./ sum(confusion, 2);
overall = sum(diag(confusion)) / sum(confusion, "all");
average = mean(perClass, "omitnan");
expected = (sum(confusion, 2)' * sum(confusion, 1)') / ...
    sum(confusion, "all") ^ 2;

metrics = struct();
metrics.Classes = classes;
metrics.ConfusionMatrix = confusion;
metrics.PerClassAccuracy = perClass;
metrics.AverageAccuracy = average;
metrics.OverallAccuracy = overall;
metrics.Kappa = (overall - expected) / (1 - expected);
end
