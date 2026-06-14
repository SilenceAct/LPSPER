function filtered = average_filter_cube(cube, windowSize)
%AVERAGE_FILTER_CUBE Apply zero-padded spatial averaging to each band.

arguments
    cube double
    windowSize (1,1) double {mustBeInteger,mustBePositive} = 5
end

kernel = ones(windowSize) / windowSize ^ 2;
filtered = zeros(size(cube), "like", cube);
for band = 1:size(cube, 3)
    filtered(:, :, band) = conv2(cube(:, :, band), kernel, "same");
end
end
