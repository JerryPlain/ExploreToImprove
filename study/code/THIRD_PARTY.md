# What comes from others

The code in this folder is under the repository's MIT licence. Some of it is adapted from the projects below, whose
notices follow. Every file names its source at its top.

| Project | What is adapted here |
|---|---|
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (MIT) | `selfimprove/diffusion_policy.py`: image encoder, crops, conditional U-Net, normalization, loss and sampling loop. `selfimprove/actions.py`: conversion to absolute actions and its check, training windows. `selfimprove/train.py`: moving average of the weights, held-out demonstrations. |
| [Planning with Diffusion](https://github.com/jannerm/diffuser) (MIT) | the U-Net and its blocks, by way of Diffusion Policy, which adapted them from there |
| [robomimic](https://github.com/ARISE-Initiative/robomimic) (MIT) | the random crop, by way of Diffusion Policy, which adapted it from there. Used as a library besides: `scripts/make_dataset.py` starts robomimic's own script to draw the camera images. |
| [PyTorch3D](https://github.com/facebookresearch/pytorch3d) (BSD 3-Clause) | nothing; used as a library to convert rotations |

**Methods from papers, written anew.** `selfimprove/explore.py` holds the exploration of SOE
([arXiv 2509.19292](https://arxiv.org/abs/2509.19292)) and of SIME
([arXiv 2505.01396](https://arxiv.org/abs/2505.01396)), `selfimprove/verifier.py` the scorer of UF-OPS
([arXiv 2603.10282](https://arxiv.org/abs/2603.10282)). They follow the papers' formulas and descriptions, and no code of
their authors is in this folder. [SOE's public code](https://github.com/EricJin2002/SOE) has no licence. For the camera
images of `Transport`, `scripts/make_dataset.py` starts one script of it in a clone that you make yourself.

## MIT License

For the parts from Diffusion Policy, Planning with Diffusion and robomimic:

    Copyright (c) 2023 Columbia Artificial Intelligence and Robotics Lab   (Diffusion Policy)
    Copyright (c) 2020 Phil Wang                                           (Planning with Diffusion)
    Copyright (c) 2022 Michael Janner and Yilun Du                         (Planning with Diffusion)
    Copyright (c) 2021 Stanford Vision and Learning Lab                    (robomimic)

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## BSD 3-Clause License

For PyTorch3D:

    Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

    Redistribution and use in source and binary forms, with or without modification,
    are permitted provided that the following conditions are met:

     * Redistributions of source code must retain the above copyright notice, this
       list of conditions and the following disclaimer.

     * Redistributions in binary form must reproduce the above copyright notice,
       this list of conditions and the following disclaimer in the documentation
       and/or other materials provided with the distribution.

     * Neither the name Meta nor the names of its contributors may be used to
       endorse or promote products derived from this software without specific
       prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
    ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
    WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
    ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
    (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
    LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
    ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
    SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
