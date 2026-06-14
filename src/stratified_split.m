function [trainIndex, testIndex] = stratified_split(labels, ratio, seed)
%STRATIFIED_SPLIT Create a reproducible class-stratified split.

arguments
    labels double
    ratio (1,1) double {mustBePositive}
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 1
end

labels = labels(:);
rng(seed, "twister");
classes = unique(labels, "stable");
trainIndex = zeros(0, 1);
for classId = classes'
    members = find(labels == classId);
    if ratio < 1
        count = round(numel(members) * ratio);
    else
        count = round(ratio);
    end
    count = max(1, min(count, numel(members) - 1));
    selected = randperm(numel(members), count);
    trainIndex = [trainIndex; members(selected(:))]; %#ok<AGROW>
end
trainIndex = sort(trainIndex);
testIndex = setdiff((1:numel(labels))', trainIndex);
end
