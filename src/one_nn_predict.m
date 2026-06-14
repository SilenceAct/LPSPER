function predictions = one_nn_predict(trainX, trainLabels, testX, standardize, blockSize)
%ONE_NN_PREDICT Euclidean one-nearest-neighbor classification.

arguments
    trainX double
    trainLabels double
    testX double
    standardize (1,1) logical = true
    blockSize (1,1) double {mustBeInteger,mustBePositive} = 5000
end

if standardize
    center = mean(trainX, 1);
    scale = std(trainX, 0, 1);
    scale(scale == 0) = 1;
    trainX = (trainX - center) ./ scale;
    testX = (testX - center) ./ scale;
end

trainLabels = trainLabels(:);
predictions = zeros(size(testX, 1), 1, "like", trainLabels);
trainNorm = sum(trainX .^ 2, 2)';
for first = 1:blockSize:size(testX, 1)
    last = min(first + blockSize - 1, size(testX, 1));
    block = testX(first:last, :);
    distance = sum(block .^ 2, 2) + trainNorm - 2 * (block * trainX');
    [~, nearest] = min(distance, [], 2);
    predictions(first:last) = trainLabels(nearest);
end
end
