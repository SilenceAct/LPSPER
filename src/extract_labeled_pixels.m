function [X, labels, linearIndex] = extract_labeled_pixels(cube, groundTruth)
%EXTRACT_LABELED_PIXELS Convert labeled HSI pixels into a sample matrix.

if size(cube, 1) ~= size(groundTruth, 1) || ...
        size(cube, 2) ~= size(groundTruth, 2)
    error("LPSPER:SizeMismatch", ...
        "The cube and ground-truth image must have matching spatial sizes.");
end

classes = unique(groundTruth(groundTruth > 0), "stable");
linearIndex = zeros(0, 1);
labels = zeros(0, 1);
for classId = classes'
    classIndex = find(groundTruth == classId);
    linearIndex = [linearIndex; classIndex]; %#ok<AGROW>
    labels = [labels; repmat(classId, numel(classIndex), 1)]; %#ok<AGROW>
end
pixels = reshape(cube, [], size(cube, 3));
X = double(pixels(linearIndex, :));
labels = double(labels);
end
